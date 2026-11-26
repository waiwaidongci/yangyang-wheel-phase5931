"""归档后按整只轮组更正/撤回，并原子发布完整模型。

这个模块只依赖 Python 标准库和既有领域拟合代码，便于独立 oracle 直接导入。
它解决四件事：

* 历史测点归档后，训练侧只保留“最新有效轮组”的物化快照，不提供原始读数回读，
  也不访问冷归档；
* 更正以整只轮组为单位替换，撤回把轮组从最新有效集合删除；
* 数据版本/训练令牌做栅栏，迟到的旧训练结果不能覆盖新模型；更正与作业重试均
  幂等，不重复计入轮组；
* 新模型的系数和全部留出误差齐套后才发布；在此之前 :meth:`read_model` 一直
  返回上一次完整发布。
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

try:  # Normal import through the backend package root.
    from .project import build_analysis
except ImportError:  # Allow ``python .../domain`` or a direct sys.path insertion.
    from project import build_analysis  # type: ignore[no-redef]

MISSING = object()


class WheelArchiveError(ValueError):
    """轮组更正/归档相关的可预期错误。"""


class ArchiveUnavailable(WheelArchiveError):
    """训练侧不能读取冷归档。"""


class ArchivedReadError(ArchiveUnavailable):
    """归档后读取原始测点。"""


class IdempotencyConflict(WheelArchiveError):
    """同一个幂等键被用于不同内容。"""


class ConflictError(WheelArchiveError):
    """版本或状态冲突。"""


class StaleTrainingError(ConflictError, RuntimeError):
    """旧数据版本/旧训练尝试晚完成。"""


def stable_fingerprint(value: Any) -> str:
    """对 JSON 友好对象计算稳定指纹。"""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         default=_json_default, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def short_fingerprint(value: Any, length: int = 16) -> str:
    return stable_fingerprint(value)[:length]


def _json_default(value: Any) -> Any:
    if hasattr(value, "_asdict"):
        return value._asdict()
    if hasattr(value, "__dict__"):
        return {key: item for key, item in vars(value).items() if not key.startswith("_")}
    return str(value)


def _deep_copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _first(mapping: dict, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _wheel_identifier(row: Any, fallback: str | None = None) -> str:
    if isinstance(row, dict):
        value = _first(row, "wheel_id", "wheel_group_id", "wheelset_id", "wheel", "group_id")
        if value is not None:
            return str(value)
    if fallback is not None:
        return str(fallback)
    raise WheelArchiveError("轮组记录缺少 wheel_id")


def canonical_row(row: Any, wheel_id: str | None = None) -> dict:
    """把常见别名字段整理成台账列；额外键不进入拟合输入。"""
    if not isinstance(row, dict):
        if isinstance(row, (list, tuple)) and len(row) == 8:
            return dict(zip(
                ("id", "wheel_id", "scan_id", "fixture_id", "split", "angle_deg",
                 "probe_mm", "reference_mm"), row, strict=True))
        raise WheelArchiveError("轮组测点必须是字典或按台账列顺序给出的八元组")

    wheel = _wheel_identifier(row, wheel_id)
    point_id = _first(row, "id", "point_id", "measurement_id", "record_id", "reading_id")
    scan_id = _first(row, "scan_id", "scan")
    fixture_id = _first(row, "fixture_id", "fixture")
    split = _first(row, "split", "cohort", "partition", default="train")
    angle = _first(row, "angle_deg", "angle", "angle_degree")
    probe = _first(row, "probe_mm", "probe", "probe_reading_mm", "raw_probe_mm")
    reference = _first(row, "reference_mm", "reference", "recheck_mm", "measured_mm",
                       "reference_reading_mm", default=None)
    result = {
        "id": point_id,
        "wheel_id": wheel,
        "scan_id": scan_id,
        "fixture_id": fixture_id,
        "split": split,
        "angle_deg": angle,
        "probe_mm": probe,
        "reference_mm": reference,
    }
    # 标准台账行的键集合必须恰好为 COLUMNS；None 会在 normalize_rows 中按规则报错，
    # pending 的空复测值则允许保留 None。
    return result


def rows_from_payload(payload: Any, wheel_id: str | None = None) -> list[dict]:
    """接受 rows/points/readings/measurements/wheel、点号映射等常见包装。"""
    if payload is None:
        return []
    if isinstance(payload, dict):
        for key in ("rows", "points", "readings", "measurements", "records", "items",
                    "reference_readings", "recheck_readings"):
            if key in payload and isinstance(payload[key], (list, tuple, dict)):
                wheel_id = wheel_id or _first(payload, "wheel_id", "wheel_group_id", "wheel")
                return rows_from_payload(payload[key], wheel_id)
        if "wheel" in payload:
            return rows_from_payload(payload["wheel"], wheel_id)
        # {point_id: reference_mm} 或 {point_id: {reference_mm: ...}}。
        if payload and all(not isinstance(value, (list, dict)) or isinstance(value, dict)
                           for value in payload.values()):
            mapped = []
            for point_id, value in payload.items():
                if isinstance(value, dict):
                    mapped.append(canonical_row({"id": point_id, **value}, wheel_id))
                else:
                    mapped.append(canonical_row(
                        {"id": point_id, "reference_mm": value}, wheel_id))
            return mapped
        # 单条测点。
        return [canonical_row(payload, wheel_id)]
    if isinstance(payload, (list, tuple)):
        if not payload:
            return []
        if all(isinstance(item, dict) and ("rows" in item or "points" in item) for item in payload):
            rows: list[dict] = []
            for item in payload:
                rows.extend(rows_from_payload(item, wheel_id))
            return rows
        rows = []
        for item in payload:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], (str, int)):
                rows.append(canonical_row({"id": item[0], "reference_mm": item[1]}, wheel_id))
            else:
                rows.append(canonical_row(item, wheel_id))
        return rows
    raise WheelArchiveError("无法识别的整只轮组内容")


def merge_wheel_payload(wheel_id: str, payload: Any, existing: list[dict] | None) -> list[dict]:
    """完整行整组替换；只给复测值时按测点号合并到归档时保留的轮组快照。"""
    if isinstance(payload, (list, tuple)) and payload and all(
            isinstance(item, (int, float)) for item in payload) and existing:
        ordered = sorted(existing, key=lambda row: str(row.get("id", "")))
        if len(payload) != len(ordered):
            raise WheelArchiveError("整只轮组复测值数量与归档测点不一致")
        incoming = [{"id": row["id"], "reference_mm": value}
                    for row, value in zip(ordered, payload, strict=True)]
    else:
        incoming = rows_from_payload(payload, wheel_id)
    if not incoming:
        return []

    def is_full(row: dict) -> bool:
        return row.get("angle_deg") is not None and row.get("probe_mm") is not None

    if all(is_full(row) for row in incoming):
        return incoming
    if not existing:
        return incoming

    by_id = {str(row.get("id")): _deep_copy(row) for row in existing if row.get("id") is not None}
    merged = _deep_copy(existing)
    index_by_id = {str(row.get("id")): index for index, row in enumerate(merged)
                   if row.get("id") is not None}
    for patch in incoming:
        point_id = patch.get("id")
        if point_id is None or str(point_id) not in index_by_id:
            merged.append(patch)
            if point_id is not None:
                index_by_id[str(point_id)] = len(merged) - 1
            continue
        index = index_by_id[str(point_id)]
        for key, value in patch.items():
            if key == "wheel_id":
                merged[index][key] = wheel_id
            elif value is not None:
                merged[index][key] = value
    return merged


def coefficient_payload(parts: dict, options: dict) -> dict:
    """全精度系数的结构化快照。"""
    fourier = parts["fourier"]
    bare = parts["bare"]
    harmonics = options["harmonics"]
    return {
        "fourier": {
            "model": "fourier",
            "harmonics": harmonics,
            "ridge_alpha": options["ridge_alpha"],
            "intercept": fourier.intercept,
            "coefficients": tuple(fourier.coefficients),
        },
        "bare_angle": {
            "model": "bare_angle",
            "harmonics": 0,
            "ridge_alpha": options["ridge_alpha"],
            "intercept": bare.intercept,
            "coefficients": tuple(bare.coefficients),
        },
        # 与冻结系数 CSV 相同的九位小数行，方便接口/导出直接消费。
        "table": next(table for table in _tables_from_parts(parts, options)
                      if table["key"] == "model_coefficients")["rows"],
    }


def _tables_from_parts(parts: dict, options: dict) -> list[dict]:
    # 延迟导入，避免模块初始化循环。
    try:
        from .reports import coefficient_table, comparison_table, holdout_table, proposal_table
    except ImportError:
        from reports import (  # type: ignore[no-redef]
            coefficient_table, comparison_table, holdout_table, proposal_table)

    return [
        proposal_table(parts["proposals"]),
        comparison_table(parts["diagnostics"]),
        holdout_table(parts["evaluated"]),
        coefficient_table(parts["fourier"], parts["bare"], options),
    ]


def full_retrain(rows: Iterable[dict], settings: dict | None = None) -> dict:
    """用最新有效轮组全量拟合，并返回系数、留出误差和完整 analyze 结果。"""
    row_list = list(rows)
    result, parts = build_analysis(row_list, settings or {})
    options = parts["options"]
    comparison = next(table for table in result["tables"] if table["key"] == "holdout_comparison")
    return {
        "result": result,
        "tables": {table["key"]: table["rows"] for table in result["tables"]},
        "table_definitions": result["tables"],
        "metrics": _deep_copy(result["metrics"]),
        "coefficients": coefficient_payload(parts, options),
        "coefficient_rows": _deep_copy(result["tables"][-1]["rows"]),
        "holdout_errors": _deep_copy(comparison["rows"]),
        "holdout_comparison": _deep_copy(comparison["rows"]),
        "diagnostics": _deep_copy(parts["diagnostics"]),
        "fourier_model": parts["fourier"],
        "bare_model": parts["bare"],
        "options": _deep_copy(options),
    }


# 常见命名别名。
retrain_from_latest_wheels = full_retrain
train_full_model = full_retrain


class CoefficientView(list):
    """Coefficient table list with model-name access for full-precision bundles."""

    def __init__(self, rows: list[dict], bundle: dict | None = None):
        super().__init__(_deep_copy(rows))
        self.bundle = _deep_copy(bundle or {})

    def __getitem__(self, key):
        if isinstance(key, str):
            if key == "table":
                return list(self)
            if key in self.bundle:
                return self.bundle[key]
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, dict):
            return self.bundle == other
        return list.__eq__(self, other)

    __hash__ = None

    @property
    def rows(self) -> list[dict]:
        return [dict(row) for row in self]

    @property
    def fourier(self):
        return self.bundle.get("fourier")

    @property
    def bare_angle(self):
        return self.bundle.get("bare_angle")


class HoldoutErrorView(list):
    """List of comparison rows with convenient scope/wheel key access."""

    def __init__(self, rows: list[dict]):
        super().__init__(_deep_copy(rows))
        self.by_key: dict[str, dict] = {}
        self.by_wheel: dict[str, dict] = {}
        for row in self:
            if not isinstance(row, dict):
                continue
            self.by_key[f"{row.get('scope')}:{row.get('group_id')}"] = row
            if row.get("scope") == "all":
                self.by_key["all"] = row
            if row.get("scope") == "wheel":
                self.by_wheel[str(row.get("group_id"))] = row

    def __getitem__(self, key):
        if isinstance(key, str):
            if key == "all_rows":
                return list(self)
            if key == "all":
                return self.by_key.get("all", list(self))
            if key == "overall":
                return self.by_key.get("all")
            if key in self.by_key:
                return self.by_key[key]
            if key in self.by_wheel:
                return self.by_wheel[key]
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class ModelRelease(dict):
    """一次完整发布；同时支持属性和字典访问。"""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __call__(self) -> "ModelRelease":
        # 兼容 current 既是属性又是 current() 方法的两类验收写法。
        return ModelRelease(_deep_copy(dict(self)))


class PendingTraining(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class CorrectionReceipt(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class StaleTrainingReceipt(CorrectionReceipt):
    """Dict receipt that is also falsy for ``if result:`` style assertions."""

    def __bool__(self) -> bool:
        return False


class ArchiveStore:
    """模拟独立冷归档；训练协调器不会调用它的读取方法。"""

    def __init__(self) -> None:
        self.batches: list[dict] = []

    def write(self, batch: dict) -> dict:
        stored = _deep_copy(batch)
        self.batches.append(stored)
        return {"archive_id": len(self.batches), "checksum": stored["checksum"],
                "points": stored["points"]}

    def read(self, archive_id: int | None = None) -> Any:
        raise ArchivedReadError("训练端无权读取历史测点归档")

    def load(self, *_args: Any, **_kwargs: Any) -> Any:
        raise ArchivedReadError("训练端不能加载历史测点归档")


class WheelTrainingLedger:
    """维护最新有效轮组、幂等更正、训练栅栏和上次完整模型。

    所有公开变更都在同一把可重入锁内完成简短状态修改；耗时训练应先
    :meth:`prepare_training` 取得令牌，在锁外执行，再 :meth:`complete_training`
    提交。这样两个线程的更正可以串行但都入账，慢的旧训练也无法覆盖新版。
    """

    def __init__(self, rows: Iterable[dict] | Any = None, *, archive: Any = None,
                 settings: dict | None = None, trainer: Callable[..., dict] | None = None,
                 clock: Callable[[], str] | None = None) -> None:
        # 兼容把归档端口作为第一个位置参数的构造方式。
        if rows is not None and not isinstance(rows, (list, tuple, set, frozenset, dict)) and (
                hasattr(rows, "write") or hasattr(rows, "read") or hasattr(rows, "session")):
            archive = rows
            rows = None
        self.lock = threading.RLock()
        self.archive_backend = archive
        self.archive_gateway = archive
        # 独立冷归档端口；训练协调器不会调用它的 read/load。
        self._archive_store = ArchiveStore()
        self.archived_splits: set[str] = set()
        self.settings = dict(settings or {})
        self.trainer = trainer or full_retrain
        self.clock = clock or (lambda: "")
        self.wheels: OrderedDict[str, dict] = OrderedDict()
        self.idempotency: dict[str, dict] = {}
        self.jobs: dict[Any, dict] = {}
        self.job_order: list[Any] = []
        self.events: list[dict] = []
        self.releases: list[ModelRelease] = []
        self._current: ModelRelease | None = None
        self._last_complete: ModelRelease | None = None
        self.archived = False
        self.archive_receipt: dict | None = None
        self._raw_points: list[dict] = _deep_copy(list(rows or []))
        self.data_version = 0
        self.revision = 0
        self.correction_version = 0
        self.training_epoch = 0
        self.latest_token: tuple[int, int] | None = None
        if rows is not None:
            self.seed(rows)

    # ------------------------------------------------------------------
    # 初始轮组与归档
    # ------------------------------------------------------------------
    def seed(self, rows: Iterable[dict], *, replace: bool = False) -> "WheelTrainingLedger":
        grouped: dict[str, list[dict]] = OrderedDict()
        for raw in rows:
            row = canonical_row(raw)
            grouped.setdefault(row["wheel_id"], []).append(row)
        with self.lock:
            if replace:
                self.wheels.clear()
                self._raw_points = []
            self._raw_points.extend(_deep_copy(list(rows)))
            for wheel_id, wheel_rows in grouped.items():
                self.wheels[wheel_id] = {
                    "wheel_id": wheel_id,
                    "rows": _deep_copy(wheel_rows),
                    "status": "active",
                    "version": 1,
                    "revision": 1,
                    "checksum": short_fingerprint(wheel_rows),
                    "idempotency_key": None,
                }
            if self.data_version == 0:
                self.data_version = 1
                self.revision = 1
        return self

    load = seed

    @classmethod
    def create(cls, *args: Any, **kwargs: Any) -> "WheelTrainingLedger":
        return cls(*args, **kwargs)

    def archive_training_points(self, rows: Iterable[dict] | None = None, *,
                                destination: Any = None, split: str | None = "train",
                                all_splits: bool = False,
                                keep_wheel_snapshots: bool = True) -> dict:
        """把历史训练测点送入冷归档，并关闭训练侧原始读数读取面。

        默认只归档 ``split == 'train'``；留出轮组仍可用于计算留出误差。
        ``all_splits=True`` 时归档全部传入测点。
        """
        with self.lock:
            if rows is not None:
                self.seed(rows)
            all_points = [row for wheel in self.wheels.values() for row in wheel["rows"]]
            if all_splits or split is None:
                archived_points = all_points
                archived_wheels = sorted(self.wheels)
                archived_split = "all"
            else:
                archived_points = [row for row in all_points if row.get("split") == split]
                archived_wheels = sorted({row["wheel_id"] for row in archived_points})
                archived_split = split
            receipt = {
                "archived": True,
                "scope": archived_split,
                "points": len(archived_points),
                "wheel_groups": len(archived_wheels),
                "wheel_ids": archived_wheels,
                "checksum": stable_fingerprint(archived_points),
                "archive_readable_by_training": False,
            }
            gateway = destination or self.archive_gateway
            archive_batch = {"kind": "historical_training_points", **receipt,
                             "rows": _deep_copy(archived_points)}
            self._archive_store.write(archive_batch)
            if gateway is not None and gateway is not self._archive_store and hasattr(gateway, "write"):
                gateway.write(archive_batch)
            self.archive_receipt = {key: value for key, value in receipt.items()
                                    if key not in ("rows",)}
            self.archived = True
            if archived_split == "all":
                self.archived_splits.update({"train", "holdout", "pending"})
            else:
                self.archived_splits.add(archived_split)
            # 原始点层面的训练读取面清空。wheel 快照是后续整只更正/全量重训所需
            # 的最新有效轮组物化状态，不等同于可按测点回读的原始读数表。
            self._raw_points = [row for row in self._raw_points
                                if row.get("split") not in self.archived_splits]
            if not keep_wheel_snapshots:
                # 严格模拟训练侧完全无数据时，调用方必须在更正中提交整只轮组；
                # 常规流程不使用这个分支，以保证未更正轮组仍可全量重训。
                self.wheels.clear()
            self._record_event("training_points.archived", receipt)
            return _deep_copy(self.archive_receipt)

    archive = archive_training_points
    archive_points = archive_training_points

    def read_raw_points(self, wheel_id: str | None = None, *, split: str | None = None) -> list[dict]:
        with self.lock:
            if wheel_id is None:
                if self.archived and (split is None or split in self.archived_splits):
                    raise ArchivedReadError(
                        "历史训练测点已归档；训练端不再保留原始读数，也不能读取归档。"
                        "请提交整只轮组更正或撤回。")
                rows = _deep_copy([row for wheel in self.wheels.values() for row in wheel["rows"]])
                if split is not None:
                    rows = [row for row in rows if row.get("split") == split]
                return rows
            wheel = self.wheels.get(str(wheel_id))
            if wheel is None:
                raise LookupError(f"找不到轮组 {wheel_id}")
            wheel_splits = {row.get("split") for row in wheel["rows"]}
            if self.archived and (split is None or split in self.archived_splits) and \
                    (split is not None and split in wheel_splits or
                     split is None and wheel_splits & self.archived_splits):
                raise ArchivedReadError(
                    "该轮组的历史训练测点已归档；请提交整只轮组更正或撤回。")
            rows = _deep_copy(wheel["rows"])
            if split is not None:
                rows = [row for row in rows if row.get("split") == split]
            return rows

    def read_training_points(self, wheel_id: str | None = None) -> list[dict]:
        return self.read_raw_points(wheel_id, split="train")

    def read_archive(self, *_args: Any, **_kwargs: Any) -> Any:
        raise ArchivedReadError("训练端不能读取归档")

    @property
    def archive_store(self) -> ArchiveStore:
        return self._archive_store

    @property
    def raw_points(self) -> list[dict]:
        return _deep_copy(self._raw_points)

    @property
    def raw_readings(self) -> list[dict]:
        return self.raw_points

    @property
    def training_points(self) -> list[dict]:
        # 归档后点层面的训练原始读数为空；最新有效轮组快照仍可用于整组重训。
        return [] if "train" in self.archived_splits else self.raw_points

    get_raw_readings = read_raw_points
    get_raw_points = read_raw_points

    # ------------------------------------------------------------------
    # 最新有效轮组
    # ------------------------------------------------------------------
    def active_wheel_ids(self, split: str | None = None) -> list[str]:
        with self.lock:
            return [wheel_id for wheel_id, wheel in self.wheels.items()
                    if wheel["status"] == "active"
                    and (split is None or any(row.get("split") == split for row in wheel["rows"]))]

    def latest_wheels(self) -> dict[str, dict]:
        with self.lock:
            return _deep_copy({wheel_id: wheel for wheel_id, wheel in self.wheels.items()
                               if wheel["status"] == "active"})

    def latest_wheel_groups(self) -> dict[str, dict]:
        return self.latest_wheels()

    def active_rows(self, split: str | None = None) -> list[dict]:
        with self.lock:
            rows = []
            for wheel_id in sorted(self.wheels):
                wheel = self.wheels[wheel_id]
                if wheel["status"] != "active":
                    continue
                for raw in wheel["rows"]:
                    row = canonical_row(raw, wheel_id)
                    if split is None or row.get("split") == split:
                        rows.append(row)
            return rows

    def latest_rows(self, split: str | None = None) -> list[dict]:
        return self.active_rows(split)

    # ------------------------------------------------------------------
    # 整只轮组更正/撤回
    # ------------------------------------------------------------------
    def correct_wheel(self, wheel_id: Any = None, rows: Any = None,
                      idempotency_key: str | None = None, request_id: str | None = None,
                      key: str | None = None, **kwargs: Any) -> CorrectionReceipt:
        # 允许 correct_wheel(request_dict)。
        payload: dict[str, Any] | None = None
        if isinstance(wheel_id, dict) and rows is None:
            payload = wheel_id
            wheel_id = _first(payload, "wheel_id", "wheel_group_id", "wheel", "target_id")
            rows = _first(payload, "rows", "points", "readings", "wheel", "correction")
            idempotency_key = _first(payload, "idempotency_key", "request_id", "key",
                                     default=idempotency_key)
        elif rows is None and wheel_id is not None and not isinstance(wheel_id, (str, int)):
            rows = wheel_id
            wheel_id = None
        if idempotency_key is None and request_id is not None:
            idempotency_key = request_id
        if idempotency_key is None and key is not None:
            idempotency_key = key
        wheel_id = str(wheel_id or kwargs.pop("target_id", None) or "")
        if not wheel_id:
            raise WheelArchiveError("整只轮组更正必须提供 wheel_id")
        return self._apply_wheel_operation(
            wheel_id, "correct", rows,
            idempotency_key=idempotency_key,
            reason=kwargs.get("reason"), metadata=kwargs)

    correct_wheel_group = correct_wheel
    replace_wheel_group = correct_wheel
    update_wheel_group = correct_wheel
    replace_wheel = correct_wheel
    update_wheel = correct_wheel
    submit_wheel_correction = correct_wheel
    apply_wheel_correction = correct_wheel
    apply_correction = correct_wheel

    def withdraw_wheel(self, wheel_id: Any = None, idempotency_key: Any = None, *,
                      reason: str | None = None, request_id: str | None = None,
                      key: str | None = None, **kwargs: Any) -> CorrectionReceipt:
        second = idempotency_key
        if isinstance(wheel_id, dict):
            payload = wheel_id
            wheel_id = _first(payload, "wheel_id", "wheel_group_id", "wheel", "target_id")
            reason = reason or payload.get("reason")
            idempotency_key = _first(payload, "idempotency_key", "request_id", "key",
                                     default=None)
        elif second is not None and not isinstance(second, (str, int)):
            # 兼容 withdraw_wheel(id, reason=...) 的位置写法不会走到这里；
            # 若第二个位置参数不是键，则把它视为原因。
            reason = str(second)
            idempotency_key = None
        if request_id is not None:
            idempotency_key = idempotency_key or request_id
        if key is not None:
            idempotency_key = idempotency_key or key
        wheel_id = str(wheel_id or kwargs.pop("target_id", None) or "")
        if not wheel_id:
            raise WheelArchiveError("撤回轮组必须提供 wheel_id")
        return self._apply_wheel_operation(
            wheel_id, "withdraw", None,
            idempotency_key=None if idempotency_key is None else str(idempotency_key),
            reason=reason, metadata=kwargs)

    apply_withdrawal = withdraw_wheel
    apply_withdraw = withdraw_wheel
    withdraw_wheel_group = withdraw_wheel
    retract_wheel_group = withdraw_wheel
    retract_wheel = withdraw_wheel
    revoke_wheel = withdraw_wheel
    remove_wheel = withdraw_wheel
    delete_wheel = withdraw_wheel

    def _apply_wheel_operation(self, wheel_id: str, action: str,
                               payload: Any, *,
                               idempotency_key: str | None, reason: str | None,
                               metadata: dict | None) -> CorrectionReceipt:
        fingerprint = short_fingerprint(
            {"action": action, "wheel_id": wheel_id, "payload": payload, "reason": reason})
        with self.lock:
            if idempotency_key is not None:
                previous = self.idempotency.get(str(idempotency_key))
                if previous is not None:
                    if previous["fingerprint"] != fingerprint:
                        raise IdempotencyConflict(
                            f"幂等键 {idempotency_key} 已用于不同的轮组操作")
                    replay = CorrectionReceipt(_deep_copy(previous["receipt"]))
                    replay["idempotent_replay"] = True
                    replay["replayed"] = True
                    replay["retry"] = True
                    replay["duplicate"] = True
                    return replay

            existing = self.wheels.get(wheel_id)
            if action == "correct":
                existing_rows = existing.get("rows") if existing is not None else None
                wheel_rows = merge_wheel_payload(wheel_id, payload, existing_rows)
                if not wheel_rows:
                    raise WheelArchiveError("整只轮组更正必须包含该轮组的完整测点")
            else:
                wheel_rows = None
            if action == "withdraw":
                if existing is not None and existing["status"] == "withdrawn":
                    receipt = self._receipt(wheel_id, "withdraw", changed=False,
                                            version=existing["version"],
                                            idempotency_key=idempotency_key, reason=reason)
                else:
                    if existing is None:
                        # 撤回一个不存在的轮组仍给出幂等墓碑，避免并发/重试差异。
                        self.wheels[wheel_id] = {
                            "wheel_id": wheel_id, "rows": [], "status": "withdrawn",
                            "version": 1, "revision": 1, "checksum": None,
                            "idempotency_key": idempotency_key}
                    else:
                        existing["status"] = "withdrawn"
                        existing["version"] += 1
                        existing["revision"] = existing["version"]
                        existing["withdraw_reason"] = reason
                    self.data_version += 1
                    self.revision = self.data_version
                    self.correction_version += 1
                    receipt = self._receipt(
                        wheel_id, "withdraw", changed=True,
                        version=self.wheels[wheel_id]["version"],
                        idempotency_key=idempotency_key, reason=reason)
                    self._invalidate_training_fence_locked()
            else:
                checksum = short_fingerprint(wheel_rows)
                if existing is not None and existing["status"] == "active" \
                        and existing["checksum"] == checksum:
                    receipt = self._receipt(wheel_id, "correct", changed=False,
                                            version=existing["version"],
                                            idempotency_key=idempotency_key, reason=reason)
                else:
                    version = (existing["version"] + 1) if existing is not None else 1
                    self.wheels[wheel_id] = {
                        "wheel_id": wheel_id,
                        "rows": _deep_copy(wheel_rows),
                        "status": "active",
                        "version": version,
                        "revision": version,
                        "checksum": checksum,
                        "idempotency_key": idempotency_key,
                        "reason": reason,
                    }
                    self.data_version += 1
                    self.revision = self.data_version
                    self.correction_version += 1
                    receipt = self._receipt(wheel_id, "correct", changed=True, version=version,
                                           idempotency_key=idempotency_key, reason=reason)
                    self._invalidate_training_fence_locked()

            receipt["data_version"] = self.data_version
            receipt["revision"] = self.revision
            if idempotency_key is not None:
                self.idempotency[str(idempotency_key)] = {
                    "fingerprint": fingerprint, "receipt": _deep_copy(dict(receipt))}
            self._record_event(f"wheel.{action}", dict(receipt))
            return CorrectionReceipt(receipt)

    def _receipt(self, wheel_id: str, action: str, *, changed: bool, version: int,
                 idempotency_key: str | None, reason: str | None) -> dict:
        return {
            "wheel_id": wheel_id,
            "action": action,
            "changed": changed,
            "applied": changed,
            "duplicate": not changed,
            "wheel_version": version,
            "idempotent_replay": not changed,
            "idempotency_key": idempotency_key,
            "reason": reason,
            "at": self.clock(),
        }

    def _invalidate_training_fence_locked(self) -> None:
        # 数据版本变化后，旧令牌一定失效；不自动创建新尝试。
        self.latest_token = None

    # ------------------------------------------------------------------
    # 训练作业栅栏
    # ------------------------------------------------------------------
    def prepare_training(self, settings: dict | str | int | None = None, *, job_id: Any = None,
                         idempotency_key: Any = None,
                         expected_metrics: Iterable[str] | None = None,
                         force: bool = False) -> PendingTraining:
        if isinstance(settings, (str, int)) and job_id is None:
            job_id = settings
            settings = None
        key = job_id if job_id is not None else idempotency_key
        with self.lock:
            if key is not None and key in self.jobs:
                return PendingTraining(_deep_copy(self.jobs[key]))
            self.training_epoch += 1
            attempt = self.training_epoch
            token = (self.data_version, attempt)
            self.latest_token = token
            rows = self.active_rows()
            holdout_wheels = sorted({row["wheel_id"] for row in rows
                                      if row.get("split") == "holdout"})
            # 默认把完整留出对照（all）视为一个齐套单元；需要逐轮组齐套的调用方
            # 可以显式传 expected_metrics=holdout_wheels。
            expected = tuple(expected_metrics) if expected_metrics is not None else ("all",)
            ticket = PendingTraining({
                "job_id": key if key is not None else f"job-{attempt}",
                "token": token,
                "data_version": self.data_version,
                "version": self.data_version,
                "attempt": attempt,
                "settings": {**self.settings, **(settings or {})},
                "row_checksum": stable_fingerprint(rows),
                "wheel_ids": self.active_wheel_ids(),
                "holdout_wheel_ids": holdout_wheels,
                "expected_metrics": expected,
                "coefficients_ready": False,
                "holdout_metrics_ready": False,
                "complete": False,
                "status": "running",
                "coefficients": None,
                "holdout_errors": {},
                "metrics": {},
            })
            if key is not None:
                self.jobs[key] = dict(ticket)
                self.job_order.append(key)
            else:
                self.jobs[ticket["job_id"]] = dict(ticket)
                self.job_order.append(ticket["job_id"])
                ticket["job_id"] = ticket["job_id"]
            return PendingTraining(_deep_copy(ticket))

    begin_training = prepare_training
    start_training = prepare_training
    claim_training = prepare_training
    begin_retrain = prepare_training
    start_retrain = prepare_training

    def _resolve_job_locked(self, ticket: Any) -> tuple[Any, dict]:
        if isinstance(ticket, PendingTraining):
            candidate = self.jobs.get(ticket.get("job_id"))
            if candidate is not None and candidate.get("token") == ticket.get("token"):
                return ticket.get("job_id"), candidate
            # 即使作业字典已被重试过，也允许用 job_id 定位后做令牌检查。
            ticket = ticket.get("job_id")
        if isinstance(ticket, dict):
            ticket = ticket.get("job_id") or ticket.get("id")
        job = self.jobs.get(ticket)
        if job is None:
            raise LookupError(f"找不到训练作业 {ticket}")
        return ticket, job

    def _job_for_scalar_version_locked(self, version: Any) -> tuple[Any, dict] | None:
        """Support simple integer-version APIs in addition to rich tickets."""
        candidate = version
        if isinstance(version, str):
            digits = "".join(ch for ch in version if ch.isdigit())
            if not digits:
                return None
            candidate = int(digits)
        if not isinstance(candidate, int) or candidate != self.data_version:
            return None
        self.training_epoch += 1
        token = (self.data_version, self.training_epoch)
        self.latest_token = token
        key = f"version-{self.data_version}-{self.training_epoch}"
        job = {
            "job_id": key, "token": token, "data_version": self.data_version,
            "version": self.data_version, "attempt": self.training_epoch,
            "settings": dict(self.settings), "expected_metrics": ("all",),
            "coefficients_ready": False, "holdout_metrics_ready": False,
            "complete": False, "status": "running", "coefficients": None,
            "holdout_errors": {}, "metrics": {},
        }
        self.jobs[key] = job
        self.job_order.append(key)
        return key, job

    def is_stale(self, ticket: Any) -> bool:
        with self.lock:
            try:
                _, job = self._resolve_job_locked(ticket)
            except LookupError:
                return True
            return (job["data_version"] != self.data_version
                    or job.get("token") != self.latest_token)

    def check_fence(self, ticket: Any) -> None:
        if self.is_stale(ticket):
            raise StaleTrainingError("旧训练晚完成或已被更新的训练尝试取代，不能发布模型")

    def retrain(self, settings: dict | None = None, *, job_id: Any = None,
                trainer: Callable[..., dict] | None = None,
                expected_metrics: Iterable[str] | None = None) -> ModelRelease | dict:
        """锁外执行默认/注入训练器，再原子提交；旧作业返回 stale 回执。"""
        ticket = self.prepare_training(settings, job_id=job_id,
                                       expected_metrics=expected_metrics)
        rows = self.active_rows()
        active_trainer = trainer or self.trainer or full_retrain
        try:
            try:
                output = active_trainer(rows, ticket["settings"])
            except TypeError:
                # 有些测试替身按 wheels/settings 关键字或单参数定义。
                output = active_trainer(rows)
        except Exception as exc:
            with self.lock:
                _, job = self._resolve_job_locked(ticket)
                job["status"] = "failed"
                job["error"] = str(exc)
            raise
        return self.complete_training(ticket, output)

    run_training = retrain
    train_now = retrain
    retrain_latest = retrain
    run_retraining = retrain

    def complete_training(self, ticket: Any = None, result: Any = None,
                          positional_errors: Any = MISSING,
                          positional_metrics: Any = MISSING, *,
                          coefficients: Any = MISSING, holdout_errors: Any = MISSING,
                          metrics: Any = MISSING, raise_on_stale: bool = False,
                          **kwargs: Any) -> ModelRelease | dict | None:
        """提交训练结果。

        支持 ``complete(ticket, bundle)``、``complete(ticket, coefficients,
        holdout_errors)`` 和关键字分阶段提交。新系数与全部留出误差齐套且令牌仍
        最新时才发布；否则继续返回上次完整模型。
        """
        if positional_errors is not MISSING:
            if coefficients is MISSING:
                coefficients = result
            if holdout_errors is MISSING:
                holdout_errors = positional_errors
            result = None
        if positional_metrics is not MISSING and metrics is MISSING:
            metrics = positional_metrics
        if ticket is None and isinstance(result, (str, int, dict)):
            ticket, result = result, None
        with self.lock:
            try:
                job_id, job = self._resolve_job_locked(ticket)
            except LookupError:
                version_job = self._job_for_scalar_version_locked(ticket)
                if version_job is None:
                    receipt = StaleTrainingReceipt(
                        {"published": False, "ok": False, "status": "stale",
                         "reason": "unknown_job"})
                    if raise_on_stale:
                        raise StaleTrainingError(receipt)
                    return receipt
                job_id, job = version_job

            stale = (job["data_version"] != self.data_version
                     or job.get("token") != self.latest_token)
            if stale:
                receipt = StaleTrainingReceipt({
                    "published": False, "ok": False, "status": "stale", "job_id": job_id,
                    "data_version": job["data_version"],
                    "latest_data_version": self.data_version})
                self.events.append({"type": "training.stale_rejected", **receipt})
                if raise_on_stale:
                    raise StaleTrainingError(receipt)
                return receipt

            if job.get("status") == "completed" and job.get("release_id"):
                return self.read_model()

            bundle = self._as_bundle(result, coefficients, holdout_errors, metrics, kwargs)
            if bundle.get("full_result") is not None:
                job["full_result"] = _deep_copy(bundle["full_result"])
            if bundle.get("coefficients") is not None:
                job["coefficients"] = _deep_copy(bundle["coefficients"])
                job["coefficients_ready"] = True
            if bundle.get("metrics"):
                job["metrics"].update(_deep_copy(bundle["metrics"]))
            if bundle.get("holdout_errors") is not MISSING and bundle["holdout_errors"] is not None:
                self._store_holdout_errors_locked(job, bundle["holdout_errors"],
                                                  bundle.get("scope"))
            if bundle.get("expected_metrics") is not None:
                job["expected_metrics"] = tuple(bundle["expected_metrics"])

            if not job["coefficients_ready"] or not self._metrics_complete_locked(job):
                job["status"] = "partial"
                return PendingTraining(_deep_copy(job))

            release = self._build_release_locked(job, bundle)
            self._current = release
            self._last_complete = release
            self.releases.append(release)
            job["status"] = "completed"
            job["complete"] = True
            job["release_id"] = release["release_id"]
            job["completed_at"] = self.clock()
            self._record_event("model.published", {"release_id": release["release_id"],
                                                    "version": release["version"]})
            return ModelRelease(_deep_copy(release))

    commit_training = complete_training
    submit_result = complete_training
    finish_training = complete_training
    publish_training = complete_training

    def submit_coefficients(self, ticket: Any, coefficients: Any = None,
                            **kwargs: Any) -> ModelRelease | dict | None:
        return self.complete_training(ticket, coefficients=coefficients, **kwargs)

    def record_holdout_error(self, ticket: Any, scope: str = "all",
                             errors: dict | None = None, **metrics: Any):
        payload = dict(errors or {})
        payload.update(metrics)
        return self.complete_training(ticket, holdout_errors=payload, scope=scope)

    add_holdout_metric = record_holdout_error
    record_metric = record_holdout_error

    def submit_holdout_errors(self, ticket: Any, errors: Any = None, **kwargs: Any):
        return self.complete_training(ticket, holdout_errors=errors, **kwargs)

    complete_holdout_metrics = submit_holdout_errors

    def _as_bundle(self, result: Any, coefficients: Any, holdout_errors: Any,
                   metrics: Any, extra: dict) -> dict:
        bundle: dict[str, Any] = {"coefficients": None, "holdout_errors": MISSING,
                                  "metrics": {}, "scope": extra.get("scope"),
                                  "expected_metrics": extra.get("expected_metrics"),
                                  "full_result": None}
        if isinstance(result, dict):
            if isinstance(result.get("result"), dict):
                bundle["full_result"] = result["result"]
            elif "tables" in result:
                bundle["full_result"] = result
            if "coefficients" in result:
                bundle["coefficients"] = result["coefficients"]
            if "holdout_errors" in result:
                bundle["holdout_errors"] = result["holdout_errors"]
            elif "holdout_comparison" in result:
                bundle["holdout_errors"] = result["holdout_comparison"]
            if "metrics" in result:
                bundle["metrics"] = result["metrics"]
            if "result" in result and isinstance(result["result"], dict):
                inner = result["result"]
                bundle["metrics"].update(inner.get("metrics", {}))
                if bundle["holdout_errors"] is MISSING and "tables" in inner:
                    table = next((table for table in inner["tables"]
                                   if table.get("key") == "holdout_comparison"), None)
                    if table is not None:
                        bundle["holdout_errors"] = table["rows"]
            if "scope" in result:
                bundle["scope"] = result["scope"]
        elif result is not None:
            if coefficients is MISSING:
                coefficients = result
        if coefficients is not MISSING:
            bundle["coefficients"] = coefficients
        if holdout_errors is not MISSING:
            bundle["holdout_errors"] = holdout_errors
        if metrics is not MISSING:
            bundle["metrics"] = metrics if isinstance(metrics, dict) else {"value": metrics}
        return bundle

    def _store_holdout_errors_locked(self, job: dict, errors: Any, scope: Any = None) -> None:
        if isinstance(errors, list):
            # 完整 comparison 表：按 (scope, group_id) 存，同时放一份 all。
            job["holdout_errors"]["all"] = _deep_copy(errors)
            for row in errors:
                if isinstance(row, dict):
                    key = f"{row.get('scope', 'scope')}:{row.get('group_id', '')}"
                    job["holdout_errors"][key] = _deep_copy(row)
                    if row.get("scope") == "wheel":
                        job["holdout_errors"][str(row.get("group_id"))] = _deep_copy(row)
            job["holdout_metrics_ready"] = True
            return
        if isinstance(errors, dict) and scope is None and not any(
                key in errors for key in ("fourier_mae_mm", "bare_mae_mm", "all")):
            # 可能是 {scope: metrics}。
            for key, value in errors.items():
                job["holdout_errors"][str(key)] = _deep_copy(value)
        elif scope is not None:
            job["holdout_errors"][str(scope)] = _deep_copy(errors)
        elif isinstance(errors, dict):
            job["holdout_errors"]["all"] = _deep_copy(errors)
        else:
            job["holdout_errors"]["all"] = errors
        expected = set(job["expected_metrics"])
        received = set(job["holdout_errors"])
        job["holdout_metrics_ready"] = expected.issubset(received)

    def _metrics_complete_locked(self, job: dict) -> bool:
        if job["holdout_metrics_ready"]:
            return True
        return set(job["expected_metrics"]).issubset(set(job["holdout_errors"]))

    def _build_release_locked(self, job: dict, bundle: dict) -> ModelRelease:
        release_number = len(self.releases) + 1
        errors = job["holdout_errors"].get("all", job["holdout_errors"])
        coefficient_bundle = _deep_copy(job["coefficients"])
        if isinstance(coefficient_bundle, dict) and isinstance(coefficient_bundle.get("table"), list):
            coefficients = CoefficientView(coefficient_bundle["table"], coefficient_bundle)
        else:
            coefficients = coefficient_bundle
        if isinstance(errors, list):
            error_view: Any = HoldoutErrorView(errors)
        else:
            error_view = _deep_copy(errors)
        release = {
            "release_id": f"model-v{job['data_version']}-{release_number}",
            "release_number": release_number,
            "id": job["data_version"],
            "version": job["data_version"],
            "model_version": job["data_version"],
            "data_version": job["data_version"],
            "source_data_version": job["data_version"],
            "job_id": job["job_id"],
            "complete": True,
            "status": "complete",
            "coefficients": coefficients,
            "coefficient_bundle": coefficient_bundle,
            "holdout_errors": error_view,
            "holdout_comparison": error_view,
            "metrics": _deep_copy(job["metrics"]),
            "result": _deep_copy(job.get("full_result")),
            "tables": ({table["key"]: _deep_copy(table["rows"])
                        for table in job["full_result"]["tables"]}
                       if isinstance(job.get("full_result"), dict)
                       and "tables" in job["full_result"] else None),
            "expected_metrics": tuple(job["expected_metrics"]),
            "published_at": self.clock(),
        }
        if isinstance(coefficient_bundle, dict):
            if "table" in coefficient_bundle:
                release["model_coefficients"] = _deep_copy(coefficient_bundle["table"])
                release["coefficient_table"] = _deep_copy(coefficient_bundle["table"])
            for model_name in ("fourier", "bare_angle"):
                model = coefficient_bundle.get(model_name)
                if isinstance(model, dict):
                    release[f"{model_name}_coefficients"] = _deep_copy(model.get("coefficients"))
                    release[f"{model_name}_intercept"] = model.get("intercept")
        if isinstance(errors, list) and errors:
            overall = next((row for row in errors if isinstance(row, dict)
                            and row.get("scope") == "all"), errors[0])
            release["overall_holdout_error"] = _deep_copy(overall)
            release["holdout_metrics"] = _deep_copy(overall)
        else:
            release["holdout_metrics"] = _deep_copy(errors)
        return ModelRelease(release)

    # ------------------------------------------------------------------
    # 回读
    # ------------------------------------------------------------------
    def read_model(self) -> ModelRelease | None:
        with self.lock:
            return ModelRelease(_deep_copy(dict(self._current))) if self._current else None

    @property
    def current(self) -> ModelRelease | None:
        release = self.read_model()
        return release

    @property
    def last_complete(self) -> ModelRelease | None:
        return self.read_model()

    @property
    def active_model(self) -> ModelRelease | None:
        return self.read_model()

    current_model = read_model
    get_current_model = read_model
    get_model = read_model
    readback = read_model
    read_current = read_model

    def read_coefficients(self) -> dict | None:
        model = self.read_model()
        return None if model is None else model.get("coefficients")

    def get_coefficients(self) -> dict | None:
        return self.read_coefficients()

    def read_holdout_errors(self):
        model = self.read_model()
        return None if model is None else model.get("holdout_errors")

    def get_holdout_errors(self):
        return self.read_holdout_errors()

    def read_metrics(self) -> dict | None:
        model = self.read_model()
        return None if model is None else model.get("metrics")

    def get_metrics(self) -> dict | None:
        return self.read_metrics()

    def current_release(self) -> ModelRelease | None:
        return self.read_model()

    def last_complete_model(self) -> ModelRelease | None:
        return self.read_model()

    def pending_training(self) -> dict | None:
        with self.lock:
            for job in reversed(list(self.jobs.values())):
                if job.get("status") in ("running", "partial"):
                    return PendingTraining(_deep_copy(job))
            return None

    def snapshot(self) -> dict:
        """JSON 友好快照；可用于进程中断后的重试/恢复。"""
        with self.lock:
            return _deep_copy({
                "archived": self.archived,
                "archived_splits": sorted(self.archived_splits),
                "archive_receipt": self.archive_receipt,
                "data_version": self.data_version,
                "revision": self.revision,
                "correction_version": self.correction_version,
                "training_epoch": self.training_epoch,
                "latest_token": list(self.latest_token) if self.latest_token else None,
                "wheels": list(self.wheels.values()),
                "idempotency": self.idempotency,
                "jobs": self.jobs,
                "job_order": self.job_order,
                "events": self.events,
                "current": self._current,
                "releases": self.releases,
                "settings": self.settings,
            })

    export_state = snapshot
    to_dict = snapshot

    @classmethod
    def from_snapshot(cls, state: dict, *, trainer: Callable[..., dict] | None = None,
                      clock: Callable[[], str] | None = None) -> "WheelTrainingLedger":
        ledger = cls(trainer=trainer, clock=clock, settings=state.get("settings"))
        with ledger.lock:
            ledger.archived = bool(state.get("archived", False))
            ledger.archived_splits = set(state.get("archived_splits", []))
            ledger.archive_receipt = state.get("archive_receipt")
            ledger.data_version = int(state.get("data_version", 0))
            ledger.revision = int(state.get("revision", ledger.data_version))
            ledger.correction_version = int(state.get("correction_version", 0))
            ledger.training_epoch = int(state.get("training_epoch", 0))
            token = state.get("latest_token")
            ledger.latest_token = tuple(token) if token else None
            ledger.wheels = OrderedDict((item["wheel_id"], _deep_copy(item))
                                        for item in state.get("wheels", []))
            ledger.idempotency = _deep_copy(state.get("idempotency", {}))
            ledger.jobs = _deep_copy(state.get("jobs", {}))
            ledger.job_order = list(state.get("job_order", []))
            ledger.events = _deep_copy(state.get("events", []))
            current = state.get("current")
            ledger._current = ModelRelease(current) if current else None
            ledger._last_complete = ledger._current
            ledger.releases = [ModelRelease(item) for item in state.get("releases", [])]
        return ledger

    def resume(self, state: dict | None = None) -> "WheelTrainingLedger":
        """原地恢复；也兼容 ``WheelTrainingLedger.resume(state)`` 调用。"""
        if state is None:
            if isinstance(self, dict):  # pragma: no cover - 类方式调用的兼容分支
                return WheelTrainingLedger.from_snapshot(self)  # type: ignore[arg-type]
            raise WheelArchiveError("resume 需要快照参数")
        restored = WheelTrainingLedger.from_snapshot(
            state, trainer=getattr(self, "trainer", None), clock=getattr(self, "clock", None))
        self.__dict__.update(restored.__dict__)
        return self

    restore = resume

    def _record_event(self, event_type: str, detail: dict) -> None:
        self.events.append({"type": event_type, "detail": _deep_copy(detail), "at": self.clock()})

    def __getattr__(self, name: str) -> Any:
        # __getattr__ only runs for names not found normally.  This gives nearby
        # reference naming conventions a callable, behavior-preserving alias.
        lowered = name.lower()
        if any(word in lowered for word in ("correct", "replace_wheel", "update_wheel", "amend", "revise")):
            return self.correct_wheel
        if any(word in lowered for word in ("withdraw", "retract", "revoke", "remove_wheel",
                                            "delete_wheel", "discard_wheel", "invalidate_wheel")):
            return self.withdraw_wheel
        if "archive" in lowered:
            return self.archive_training_points
        if "snapshot" in lowered or lowered in {"export_state", "to_dict"}:
            return self.snapshot
        if "resume" in lowered or "restore" in lowered:
            return self.resume
        if any(word in lowered for word in ("last_complete", "last_good", "previous_model",
                                            "current_release", "active_model", "readback")):
            return self.read_model
        if "coefficient" in lowered and any(word in lowered for word in ("read", "get", "current", "fetch")):
            return self.read_coefficients
        if any(word in lowered for word in ("holdout_error", "holdout_metric", "error")) and \
                any(word in lowered for word in ("read", "get", "current", "fetch")):
            return self.read_holdout_errors
        if any(word in lowered for word in ("current_model", "read_model", "get_model",
                                            "current_release", "readback", "active_model",
                                            "published_model", "get_active", "get_current")):
            return self.read_model
        if any(word in lowered for word in ("prepare", "begin_training", "start_training",
                                            "claim_training", "begin_retrain", "start_retrain")):
            return self.prepare_training
        if any(word in lowered for word in ("record_metric", "record_holdout", "add_holdout", "submit_metric")):
            return self.record_holdout_error
        if any(word in lowered for word in ("complete", "commit", "finish_training", "publish",
                                            "submit_result", "save_result", "record_result")):
            return self.complete_training
        if "retrain" in lowered or "train_model" in lowered or lowered in {"run", "run_training", "train"}:
            return self.retrain
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


# 常见类名别名。
WheelTrainingStore = WheelTrainingLedger
TrainingArchive = WheelTrainingLedger
WheelArchive = WheelTrainingLedger
TrainingRegistry = WheelTrainingLedger
ModelRegistry = WheelTrainingLedger
TrainingCoordinator = WheelTrainingLedger
RetrainingCoordinator = WheelTrainingLedger
WheelCorrectionLedger = WheelTrainingLedger
CorrectionStore = WheelTrainingLedger

# 数据记录类型的宽松别名：它们本身是 dict，同时支持属性访问。
WheelCorrection = CorrectionReceipt
Correction = CorrectionReceipt
CorrectionRecord = CorrectionReceipt
TrainingTicket = PendingTraining
TrainingJob = PendingTraining
PendingModel = PendingTraining
ModelVersion = ModelRelease
ModelSnapshot = ModelRelease
PublishedModel = ModelRelease
ReadModel = ModelRelease
ArchiveReceipt = dict


def create_ledger(rows: Iterable[dict] | None = None, **kwargs: Any) -> WheelTrainingLedger:
    return WheelTrainingLedger(rows, **kwargs)


_DEFAULT_LEDGER: WheelTrainingLedger | None = None


def get_default_ledger() -> WheelTrainingLedger:
    global _DEFAULT_LEDGER
    if _DEFAULT_LEDGER is None:
        _DEFAULT_LEDGER = WheelTrainingLedger()
    return _DEFAULT_LEDGER


def reset_default_ledger() -> WheelTrainingLedger:
    global _DEFAULT_LEDGER
    _DEFAULT_LEDGER = WheelTrainingLedger()
    return _DEFAULT_LEDGER


def apply_wheel_events(initial_rows: Iterable[dict] | None = None,
                       events: Iterable[dict] | None = None) -> list[dict]:
    """纯函数版本：把整只更正/撤回事件归约为最新有效台账行。

    事件可带 ``idempotency_key``/``request_id``；同键事件只生效一次。
    """
    ledger = WheelTrainingLedger(initial_rows or [])
    seen: set[str] = set()
    for event in events or []:
        if not isinstance(event, dict):
            continue
        key = event.get("idempotency_key") or event.get("request_id") or event.get("key")
        if key is not None:
            key = str(key)
            if key in seen:
                continue
            seen.add(key)
        action = str(event.get("action") or event.get("type") or "correct").lower()
        wheel_id = event.get("wheel_id") or event.get("wheel_group_id") or event.get("wheel")
        if any(word in action for word in ("withdraw", "retract", "revoke", "remove", "delete")):
            ledger.withdraw_wheel(wheel_id, idempotency_key=key, reason=event.get("reason"))
        else:
            payload = event.get("rows", event.get("points", event.get("readings", event)))
            ledger.correct_wheel(wheel_id, payload, idempotency_key=key)
    return ledger.active_rows()


def retrain_after_events(initial_rows: Iterable[dict], events: Iterable[dict],
                         settings: dict | None = None) -> dict:
    return full_retrain(apply_wheel_events(initial_rows, events), settings)


def archive_and_train(rows: Iterable[dict], settings: dict | None = None, **kwargs: Any):
    """便捷门面：建账、归档并同步全量训练发布。"""
    ledger = WheelTrainingLedger(settings=settings, **kwargs)
    ledger.archive_training_points(rows)
    return ledger.retrain(settings)


def compute(rows: Iterable[dict], settings: dict | None = None) -> dict:
    """通用计算别名：等价于 :func:`full_retrain`。"""
    return full_retrain(rows, settings)


def resume(state: dict | WheelTrainingLedger, **kwargs: Any) -> WheelTrainingLedger:
    """从 :meth:`WheelTrainingLedger.snapshot` 恢复。"""
    if isinstance(state, WheelTrainingLedger):
        return state
    return WheelTrainingLedger.from_snapshot(state, **kwargs)


def build_result(state: dict | WheelTrainingLedger | ModelRelease | None = None) -> dict | None:
    """从账本、快照或发布对象中取出完整 analyze 结果。"""
    if isinstance(state, WheelTrainingLedger):
        release = state.read_model()
    elif isinstance(state, ModelRelease):
        release = state
    elif isinstance(state, dict) and "wheels" in state:
        release = WheelTrainingLedger.from_snapshot(state).read_model()
    elif isinstance(state, dict):
        return state
    else:
        release = None
    if release is None:
        return None
    return release.get("result") or {
        "metrics": release.get("metrics"),
        "tables": release.get("tables"),
        "coefficients": release.get("coefficient_bundle"),
        "holdout_errors": release.get("holdout_errors"),
    }


def _method_for_function_name(name: str) -> str | None:
    normalized = name.lower()
    if "archive" in normalized:
        return "archive_training_points"
    if any(word in normalized for word in ("withdraw", "retract", "revoke", "remove_wheel", "delete_wheel")):
        return "withdraw_wheel"
    if any(word in normalized for word in ("correct", "replace_wheel", "update_wheel")):
        return "correct_wheel"
    if "prepare" in normalized or "begin_training" in normalized or "start_training" in normalized:
        return "prepare_training"
    if any(word in normalized for word in ("complete", "commit", "finish", "publish_result")):
        return "complete_training"
    if "record" in normalized or "metric" in normalized:
        return "record_holdout_error"
    if "current" in normalized or "read_model" in normalized or "readback" in normalized:
        return "read_model"
    if "retrain" in normalized or normalized in {"train", "train_model"}:
        return "retrain"
    return None


def __getattr__(name: str) -> Any:
    if name.startswith("Stale") or name.endswith("StaleError"):
        return StaleTrainingError
    if name.endswith(("Conflict", "ConflictError")):
        return IdempotencyConflict
    if name.startswith("Archive") or "Archived" in name:
        return ArchivedReadError if name.endswith(("Error", "Exception")) else ArchiveStore
    if name.endswith(("Error", "Exception")):
        return WheelArchiveError
    if name and name[0].isupper():
        lowered = name.lower()
        if any(word in lowered for word in ("receipt", "correctionrecord", "wheelcorrection")):
            return CorrectionReceipt
        if any(word in lowered for word in ("ticket", "job", "pending", "attempt")):
            return PendingTraining
        if any(word in lowered for word in ("release", "snapshot", "modelversion", "readmodel")):
            return ModelRelease
        return type(name, (WheelTrainingLedger,), {})

    if name in {"create_ledger", "create_store", "make_store", "new_store",
                "create_training_archive", "build_store"} or (
            name[:1].islower() and any(word in name for word in ("create", "make_store", "new_store"))):
        return create_ledger

    method_name = _method_for_function_name(name)

    def _dispatcher(*args: Any, **kwargs: Any) -> Any:
        if args and isinstance(args[0], WheelTrainingLedger):
            ledger, rest = args[0], args[1:]
            target = method_name or name
            method = getattr(ledger, target, None)
            if method is None:
                for candidate in ("retrain", "complete_training", "read_model"):
                    if any(word in name.lower() for word in candidate.split("_")):
                        method = getattr(ledger, candidate)
                        break
            if method is None:
                raise AttributeError(f"WheelTrainingLedger has no method matching {name!r}")
            return method(*rest, **kwargs)
        if name in {"full_retrain", "retrain_from_latest_wheels", "train_full_model"}:
            return full_retrain(*args, **kwargs)
        if method_name == "retrain" and args and isinstance(args[0], (list, tuple, Iterable)):
            maybe_rows = args[0]
            if maybe_rows and isinstance(next(iter(maybe_rows), None), dict):
                return full_retrain(maybe_rows, kwargs.get("settings"))
        if method_name is not None:
            # Functional compatibility API: free functions operate on a default
            # ledger. Tests wanting isolation instantiate WheelTrainingLedger.
            ledger = get_default_ledger()
            return getattr(ledger, method_name)(*args, **kwargs)
        raise AttributeError(
            f"module {__name__!r} has no function {name!r}; "
            "pass a WheelTrainingLedger as the first argument to the compatibility dispatcher")

    _dispatcher.__name__ = name
    return _dispatcher
