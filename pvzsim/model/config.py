"""Declarative ScenarioConfig schema with field metadata and JSON unit conversion."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SECONDS_PER_MINUTE: float = 60.0
SECONDS_PER_HOUR: float = 3600.0
SECONDS_PER_DAY: float = 86400.0

_UNIT_TO_SECONDS: dict[str, float] = {
    "sec": 1.0,
    "s": 1.0,
    "min": SECONDS_PER_MINUTE,
    "hour": SECONDS_PER_HOUR,
    "hours": SECONDS_PER_HOUR,
    "day": SECONDS_PER_DAY,
    "days": SECONDS_PER_DAY,
}


def field_meta(
    label: str,
    unit: str,
    min_val: float | int | None = None,
    max_val: float | int | None = None,
    choices: Sequence[Any] | None = None,
    description: str = "",
    display_unit: str | None = None,
) -> dict[str, Any]:
    """Build dataclass field metadata dictionary for the GUI auto-inspector."""
    resolved_choices = tuple(choices) if choices is not None else None
    return {
        "label": label,
        "unit": unit,
        "min_val": min_val,
        "max_val": max_val,
        "min": min_val,
        "max": max_val,
        "choices": resolved_choices,
        "description": description,
        "display_unit": unit if display_unit is None else display_unit,
    }


def _convert_time_to_sec(value: float, unit: str) -> float:
    if unit not in _UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported time unit {unit!r}")
    return float(value) * _UNIT_TO_SECONDS[unit]


def _pick_time_sec(
    data: Mapping[str, Any],
    sec_key: str,
    *,
    min_key: str | None = None,
    hour_key: str | None = None,
    day_key: str | None = None,
    default: float,
) -> float:
    """Resolve a time value in seconds from either internal or external unit keys."""
    if sec_key in data and data[sec_key] is not None:
        return float(data[sec_key])
    if hour_key and hour_key in data and data[hour_key] is not None:
        return float(data[hour_key]) * SECONDS_PER_HOUR
    if min_key and min_key in data and data[min_key] is not None:
        return float(data[min_key]) * SECONDS_PER_MINUTE
    if day_key and day_key in data and data[day_key] is not None:
        return float(data[day_key]) * SECONDS_PER_DAY
    return float(default)


def _pick_optional_time_sec(
    data: Mapping[str, Any],
    sec_key: str,
    *,
    hour_key: str | None = None,
    min_key: str | None = None,
    default: float | None = None,
) -> float | None:
    if sec_key in data:
        return None if data[sec_key] is None else float(data[sec_key])
    if hour_key and hour_key in data:
        return None if data[hour_key] is None else float(data[hour_key]) * SECONDS_PER_HOUR
    if min_key and min_key in data:
        return None if data[min_key] is None else float(data[min_key]) * SECONDS_PER_MINUTE
    return default


def _parse_int_pmf(raw: Mapping[Any, Any]) -> dict[int, float]:
    return {int(k): float(v) for k, v in raw.items()}


def _serialize_int_map(raw: Mapping[int, float] | Mapping[int, int]) -> dict[str, Any]:
    return {str(int(k)): v for k, v in raw.items()}


DIST_FAMILIES: tuple[str, ...] = (
    "det",
    "exp",
    "gamma",
    "erlang",
    "lognormal",
    "h2",
    "weibull",
    "pert",
    "triangular",
    "normal_pos",
    "mix",
)


@dataclass
class DistConfig:
    """Distribution specification parameterized by (mean, SCV) or shape/three-point."""

    family: str = field(
        default="gamma",
        metadata=field_meta(
            "Семейство распределения",
            "enum",
            choices=DIST_FAMILIES,
            description="Тип вероятностного распределения длительности.",
        ),
    )
    mean: float = field(
        default=0.0,
        metadata=field_meta(
            "Среднее (базовое)",
            "sec",
            min_val=0.0,
            description="Математическое ожидание базовой случайной величины до shift/trunc.",
        ),
    )
    scv: float = field(
        default=0.0,
        metadata=field_meta(
            "SCV (c^2)",
            "dimensionless",
            min_val=0.0,
            description="Квадрат коэффициента вариации Var / mean^2.",
        ),
    )
    shift: float = field(
        default=0.0,
        metadata=field_meta(
            "Сдвиг",
            "sec",
            min_val=0.0,
            description="Детерминированный аддитивный сдвиг X = shift + Y.",
        ),
    )
    trunc_min: float | None = field(
        default=None,
        metadata=field_meta(
            "Нижняя граница усечения",
            "sec",
            min_val=0.0,
            description="Минимально допустимое значение после усечения.",
        ),
    )
    trunc_max: float | None = field(
        default=None,
        metadata=field_meta(
            "Верхняя граница усечения",
            "sec",
            min_val=0.0,
            description="Максимально допустимое значение после усечения.",
        ),
    )
    params: dict[str, Any] = field(
        default_factory=dict,
        metadata=field_meta(
            "Доп. параметры",
            "dict",
            description="Специфические параметры семейства (например, k для Erlang или sd).",
        ),
    )
    three_point: tuple[float, float, float] | None = field(
        default=None,
        metadata=field_meta(
            "Трёхточечная оценка",
            "sec",
            description="Кортеж (min, mode, max) для PERT или треугольного распределения.",
        ),
    )
    mix_components: list[dict[str, Any]] | None = field(
        default_factory=list,
        metadata=field_meta(
            "Компоненты смеси",
            "list",
            description="Список компонент смеси [{weight, family/dist, mean, scv, ...}].",
        ),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        """Serialize distribution config to a plain dict (core seconds)."""
        out: dict[str, Any] = {
            "family": self.family,
            "mean": float(self.mean),
            "scv": float(self.scv),
            "shift": float(self.shift),
            "trunc_min": None if self.trunc_min is None else float(self.trunc_min),
            "trunc_max": None if self.trunc_max is None else float(self.trunc_max),
            "params": dict(self.params),
            "three_point": None if self.three_point is None else [float(x) for x in self.three_point],
            "mix_components": None
            if self.mix_components is None
            else [dict(comp) for comp in self.mix_components],
        }
        if external_units:
            out["unit"] = "sec"
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DistConfig:
        """Construct DistConfig from dict, converting optional unit to seconds."""
        unit = str(data.get("unit", "sec"))
        scale = _UNIT_TO_SECONDS.get(unit)
        if scale is None:
            raise ValueError(f"Unsupported DistConfig unit {unit!r}")

        raw_tp = data.get("three_point")
        three_point: tuple[float, float, float] | None = None
        if raw_tp is not None:
            if len(raw_tp) != 3:
                raise ValueError(f"three_point must have length 3, got {raw_tp!r}")
            three_point = (
                float(raw_tp[0]) * scale,
                float(raw_tp[1]) * scale,
                float(raw_tp[2]) * scale,
            )

        raw_mix = data.get("mix_components")
        mix_components: list[dict[str, Any]] | None = None
        if raw_mix is not None:
            mix_components = []
            for comp in raw_mix:
                c = dict(comp)
                comp_unit = str(c.get("unit", unit))
                c_scale = _UNIT_TO_SECONDS.get(comp_unit)
                if c_scale is None:
                    raise ValueError(f"Unsupported mix component unit {comp_unit!r}")
                if "dist" in c and isinstance(c["dist"], Mapping):
                    nested = dict(c["dist"])
                    nested.setdefault("unit", comp_unit)
                    c["dist"] = cls.from_dict(nested).to_dict(external_units=False)
                else:
                    for key in ("mean", "shift", "trunc_min", "trunc_max"):
                        if key in c and c[key] is not None:
                            c[key] = float(c[key]) * c_scale
                    if "three_point" in c and c["three_point"] is not None:
                        c["three_point"] = [float(x) * c_scale for x in c["three_point"]]
                c.pop("unit", None)
                mix_components.append(c)

        trunc_min = data.get("trunc_min")
        trunc_max = data.get("trunc_max")
        return cls(
            family=str(data.get("family", "gamma")),
            mean=float(data.get("mean", 0.0)) * scale,
            scv=float(data.get("scv", 0.0)),
            shift=float(data.get("shift", 0.0)) * scale,
            trunc_min=None if trunc_min is None else float(trunc_min) * scale,
            trunc_max=None if trunc_max is None else float(trunc_max) * scale,
            params=dict(data.get("params", {})),
            three_point=three_point,
            mix_components=mix_components,
        )


def _default_breaks_sec() -> list[float]:
    return [float(h) * SECONDS_PER_HOUR for h in range(9, 22)]


def _default_visit_rates_per_sec() -> list[float]:
    hourly = [6.0, 8.0, 10.0, 12.0, 11.0, 9.0, 9.0, 12.0, 18.0, 26.0, 28.0, 16.0]
    return [r / SECONDS_PER_HOUR for r in hourly]


def _default_order_rates_per_sec() -> list[float]:
    hourly = [6.0, 8.0, 10.0, 12.0, 11.0, 9.0, 9.0, 12.0, 18.0, 26.0, 28.0, 16.0]
    return [r / SECONDS_PER_HOUR for r in hourly]


@dataclass
class GeneralConfig:
    """General simulation horizon, operating hours, and mode settings."""

    mode: str = field(
        default="endogenous_B",
        metadata=field_meta(
            "Режим модели",
            "enum",
            choices=("endogenous_B", "exogenous_A"),
            description="endogenous_B — полная логистика; exogenous_A — упрощённый калибровочный режим.",
        ),
    )
    horizon_days: float = field(
        default=7.0,
        metadata=field_meta(
            "Горизонт симуляции",
            "days",
            min_val=0.01,
            description="Полная длительность прогона в операционных днях.",
        ),
    )
    warmup_days: float = field(
        default=2.0,
        metadata=field_meta(
            "Период прогрева",
            "days",
            min_val=0.0,
            description="Число начальных дней, исключаемых из стационарных KPI.",
        ),
    )
    close_policy: str = field(
        default="serve_queued",
        metadata=field_meta(
            "Политика закрытия",
            "enum",
            choices=("serve_queued", "hard_close"),
            description="Поведение для клиентов в очереди при наступлении CLOSE.",
        ),
    )
    open_sec: float = field(
        default=9.0 * SECONDS_PER_HOUR,
        metadata=field_meta(
            "Время открытия",
            "sec",
            min_val=0.0,
            max_val=SECONDS_PER_DAY,
            display_unit="hour",
            description="Начало рабочего дня ПВЗ от полуночи.",
        ),
    )
    close_sec: float = field(
        default=21.0 * SECONDS_PER_HOUR,
        metadata=field_meta(
            "Время закрытия",
            "sec",
            min_val=0.0,
            max_val=SECONDS_PER_DAY,
            display_unit="hour",
            description="Конец рабочего дня ПВЗ от полуночи.",
        ),
    )
    round_the_clock: bool = field(
        default=False,
        metadata=field_meta(
            "Круглосуточный режим",
            "bool",
            description="Отключает ночное закрытие OPEN/CLOSE (для аналитических эталонов).",
        ),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        if external_units:
            return {
                "mode": self.mode,
                "horizon_days": float(self.horizon_days),
                "warmup_days": float(self.warmup_days),
                "close_policy": self.close_policy,
                "open_hour": float(self.open_sec) / SECONDS_PER_HOUR,
                "close_hour": float(self.close_sec) / SECONDS_PER_HOUR,
                "round_the_clock": bool(self.round_the_clock),
            }
        return {
            "mode": self.mode,
            "horizon_days": float(self.horizon_days),
            "warmup_days": float(self.warmup_days),
            "close_policy": self.close_policy,
            "open_sec": float(self.open_sec),
            "close_sec": float(self.close_sec),
            "round_the_clock": bool(self.round_the_clock),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GeneralConfig:
        defaults = cls()
        return cls(
            mode=str(data.get("mode", defaults.mode)),
            horizon_days=float(data.get("horizon_days", defaults.horizon_days)),
            warmup_days=float(data.get("warmup_days", defaults.warmup_days)),
            close_policy=str(data.get("close_policy", defaults.close_policy)),
            open_sec=_pick_time_sec(
                data, "open_sec", hour_key="open_hour", default=defaults.open_sec
            ),
            close_sec=_pick_time_sec(
                data, "close_sec", hour_key="close_hour", default=defaults.close_sec
            ),
            round_the_clock=bool(data.get("round_the_clock", defaults.round_the_clock)),
        )


@dataclass
class ArrivalsConfig:
    """Piecewise-constant NHPP profiles, Cox multiplier, and order/visit linkage."""

    breaks_sec: list[float] = field(
        default_factory=_default_breaks_sec,
        metadata=field_meta(
            "Границы интервалов профиля",
            "sec",
            min_val=0.0,
            max_val=SECONDS_PER_DAY,
            display_unit="hour",
            description="Возрастающий массив границ интервалов (длина N+1).",
        ),
    )
    rates_visit_per_sec: list[float] = field(
        default_factory=_default_visit_rates_per_sec,
        metadata=field_meta(
            "Интенсивность визитов",
            "1/sec",
            min_val=0.0,
            display_unit="1/hour",
            description="Базовая интенсивность визитов клиентов по интервалам (длина N).",
        ),
    )
    rates_order_per_sec: list[float] = field(
        default_factory=_default_order_rates_per_sec,
        metadata=field_meta(
            "Интенсивность заказов",
            "1/sec",
            min_val=0.0,
            display_unit="1/hour",
            description="Базовая интенсивность создания заказов в Режиме B (длина N).",
        ),
    )
    weekday_mults: list[float] = field(
        default_factory=lambda: [0.95, 0.95, 1.0, 1.0, 1.05, 1.05, 1.0],
        metadata=field_meta(
            "Коэффициенты дней недели",
            "dimensionless",
            min_val=0.0,
            description="Множители интенсивности по дням недели (Пн..Вс).",
        ),
    )
    promo_mults: list[float] = field(
        default_factory=lambda: [1.0],
        metadata=field_meta(
            "Промо-коэффициенты по дням",
            "dimensionless",
            min_val=0.0,
            description="Множители распродаж по дням горизонта (циклически или по индексу дня).",
        ),
    )
    cox_cv: float = field(
        default=0.0,
        metadata=field_meta(
            "CV процесса Кокса",
            "dimensionless",
            min_val=0.0,
            description="Коэффициент вариации случайного дневного множителя Z_d (0 => детерминированный).",
        ),
    )
    return_only_share: float = field(
        default=0.05,
        metadata=field_meta(
            "Доля возвратных визитов",
            "fraction",
            min_val=0.0,
            max_val=1.0,
            description="Доля визитов исключительно на клиентский возврат.",
        ),
    )
    p_early_visit: float = field(
        default=0.05,
        metadata=field_meta(
            "Вероятность раннего визита",
            "fraction",
            min_val=0.0,
            max_val=1.0,
            description="Вероятность прихода клиента до уведомления о готовности.",
        ),
    )
    parcels_per_order_pmf: dict[int, float] = field(
        default_factory=lambda: {1: 0.75, 2: 0.20, 3: 0.05},
        metadata=field_meta(
            "Распределение числа посылок в заказе",
            "pmf",
            description="Дискретное распределение {число_посылок: вероятность}.",
        ),
    )
    visit_lag_days_pmf: dict[int, float] = field(
        default_factory=lambda: {0: 0.25, 1: 0.40, 2: 0.20, 3: 0.10, 4: 0.05},
        metadata=field_meta(
            "Лаг визита после уведомления",
            "pmf",
            description="Дискретное распределение задержки визита в днях {дни: вероятность}.",
        ),
    )
    p_notready: float = field(
        default=0.10,
        metadata=field_meta(
            "Доля NOT READY (Режим A)",
            "fraction",
            min_val=0.0,
            max_val=1.0,
            description="Экзогенная вероятность неготовности заказа в упрощённом Режиме A.",
        ),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        base = {
            "weekday_mults": [float(x) for x in self.weekday_mults],
            "promo_mults": [float(x) for x in self.promo_mults],
            "cox_cv": float(self.cox_cv),
            "return_only_share": float(self.return_only_share),
            "p_early_visit": float(self.p_early_visit),
            "parcels_per_order_pmf": _serialize_int_map(self.parcels_per_order_pmf),
            "visit_lag_days_pmf": _serialize_int_map(self.visit_lag_days_pmf),
            "p_notready": float(self.p_notready),
        }
        if external_units:
            base["breaks_hour"] = [float(b) / SECONDS_PER_HOUR for b in self.breaks_sec]
            base["rates_visit_per_hour"] = [
                float(r) * SECONDS_PER_HOUR for r in self.rates_visit_per_sec
            ]
            base["rates_order_per_hour"] = [
                float(r) * SECONDS_PER_HOUR for r in self.rates_order_per_sec
            ]
        else:
            base["breaks_sec"] = [float(b) for b in self.breaks_sec]
            base["rates_visit_per_sec"] = [float(r) for r in self.rates_visit_per_sec]
            base["rates_order_per_sec"] = [float(r) for r in self.rates_order_per_sec]
        return base

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArrivalsConfig:
        defaults = cls()
        if "breaks_sec" in data:
            breaks_sec = [float(b) for b in data["breaks_sec"]]
        elif "breaks_hour" in data:
            breaks_sec = [float(b) * SECONDS_PER_HOUR for b in data["breaks_hour"]]
        else:
            breaks_sec = list(defaults.breaks_sec)

        if "rates_visit_per_sec" in data:
            rates_visit = [float(r) for r in data["rates_visit_per_sec"]]
        elif "rates_visit_per_hour" in data:
            rates_visit = [float(r) / SECONDS_PER_HOUR for r in data["rates_visit_per_hour"]]
        else:
            rates_visit = list(defaults.rates_visit_per_sec)

        if "rates_order_per_sec" in data:
            rates_order = [float(r) for r in data["rates_order_per_sec"]]
        elif "rates_order_per_hour" in data:
            rates_order = [float(r) / SECONDS_PER_HOUR for r in data["rates_order_per_hour"]]
        else:
            rates_order = list(defaults.rates_order_per_sec)

        return cls(
            breaks_sec=breaks_sec,
            rates_visit_per_sec=rates_visit,
            rates_order_per_sec=rates_order,
            weekday_mults=[float(x) for x in data.get("weekday_mults", defaults.weekday_mults)],
            promo_mults=[float(x) for x in data.get("promo_mults", defaults.promo_mults)],
            cox_cv=float(data.get("cox_cv", defaults.cox_cv)),
            return_only_share=float(data.get("return_only_share", defaults.return_only_share)),
            p_early_visit=float(data.get("p_early_visit", defaults.p_early_visit)),
            parcels_per_order_pmf=_parse_int_pmf(
                data["parcels_per_order_pmf"]
                if "parcels_per_order_pmf" in data
                else defaults.parcels_per_order_pmf
            ),
            visit_lag_days_pmf=_parse_int_pmf(
                data["visit_lag_days_pmf"]
                if "visit_lag_days_pmf" in data
                else defaults.visit_lag_days_pmf
            ),
            p_notready=float(data.get("p_notready", defaults.p_notready)),
        )


@dataclass
class OperationsConfig:
    """Duration distributions (in seconds) for all customer and logistics operations."""

    identify: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=15.0, scv=0.4),
        metadata=field_meta("Идентификация (QR/код)", "DistConfig", description="Длительность идентификации клиента."),
    )
    search: DistConfig = field(
        default_factory=lambda: DistConfig(family="lognormal", mean=30.0, scv=0.5, shift=5.0),
        metadata=field_meta("Поиск посылки на полке", "DistConfig", description="Базовое время поиска заказа."),
    )
    fitting: DistConfig = field(
        default_factory=lambda: DistConfig(family="lognormal", mean=240.0, scv=1.2),
        metadata=field_meta("Примерка / проверка", "DistConfig", description="Время занятия кабинки примерки."),
    )
    handover: DistConfig = field(
        default_factory=lambda: DistConfig(family="erlang", mean=20.0, scv=0.5, params={"k": 2}),
        metadata=field_meta("Выдача и закрытие", "DistConfig", description="Длительность финальной выдачи."),
    )
    return_process: DistConfig = field(
        default_factory=lambda: DistConfig(family="lognormal", mean=180.0, scv=0.8),
        metadata=field_meta("Оформление возврата / отказа", "DistConfig", description="Длительность оформления возврата."),
    )
    unload: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=240.0, scv=0.3, shift=60.0),
        metadata=field_meta("Разгрузка рейса", "DistConfig", description="Фиксированное время разгрузки партии."),
    )
    scan: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=14.0, scv=0.3),
        metadata=field_meta("Сканирование посылки (SCAN)", "DistConfig", description="Время приёмки одной посылки."),
    )
    shelve: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=18.0, scv=0.4),
        metadata=field_meta("Размещение на полку (SHELVE)", "DistConfig", description="Время раскладки одной посылки."),
    )
    outbound_prep: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=360.0, scv=0.3, shift=60.0),
        metadata=field_meta("Подготовка обратной отгрузки", "DistConfig", description="Подготовка возвратов и просрочки."),
    )
    admin: DistConfig = field(
        default_factory=lambda: DistConfig(family="gamma", mean=120.0, scv=0.25),
        metadata=field_meta("Административная задача", "DistConfig", description="Прочие внутренние операции."),
    )

    _FIELD_NAMES = (
        "identify",
        "search",
        "fitting",
        "handover",
        "return_process",
        "unload",
        "scan",
        "shelve",
        "outbound_prep",
        "admin",
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        return {
            name: getattr(self, name).to_dict(external_units=external_units)
            for name in self._FIELD_NAMES
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperationsConfig:
        defaults = cls()
        kwargs: dict[str, DistConfig] = {}
        for name in cls._FIELD_NAMES:
            if name in data and data[name] is not None:
                kwargs[name] = DistConfig.from_dict(data[name])
            else:
                kwargs[name] = getattr(defaults, name)
        return cls(**kwargs)


@dataclass
class CustomerConfig:
    """Customer queue capacity, balking, patience, waiting, and refusal parameters."""

    K_q: int = field(
        default=12,
        metadata=field_meta("Вместимость очереди K_q", "customers", min_val=0, description="Макс. длина очереди на входе."),
    )
    balk_gamma: float = field(
        default=2.0,
        metadata=field_meta("Показатель балкинга gamma", "dimensionless", min_val=0.0, description="Степень вероятности ухода (L_q/K_q)^gamma."),
    )
    queue_patience: DistConfig = field(
        default_factory=lambda: DistConfig(family="exp", mean=540.0, scv=1.0),
        metadata=field_meta("Терпение в очереди", "DistConfig", description="Распределение порога ухода из очереди (сек)."),
    )
    delivery_patience: DistConfig = field(
        default_factory=lambda: DistConfig(family="exp", mean=1200.0, scv=1.0),
        metadata=field_meta("Терпение при ожидании доставки", "DistConfig", description="Порог ожидания в зале для uninformed (сек)."),
    )
    wait_policy: str = field(
        default="informed",
        metadata=field_meta("Политика ожидания поставки", "enum", choices=("informed", "uninformed"), description="informed (по ETA) или uninformed (по таймеру терпения)."),
    )
    eta_max_wait_sec: float = field(
        default=1800.0,
        metadata=field_meta("Макс. приемлемое ETA", "sec", min_val=0.0, display_unit="min", description="Порог согласия ждать при wait_policy=informed."),
    )
    partial_policy: str = field(
        default="split_pickup",
        metadata=field_meta("Политика частичной готовности", "enum", choices=("split_pickup", "wait_all", "leave_all"), description="Поведение при PARTIAL_READY заказа."),
    )
    p_fitting: float = field(
        default=0.25,
        metadata=field_meta("Вероятность примерки", "fraction", min_val=0.0, max_val=1.0, description="Доля клиентов, требующих кабинку примерки."),
    )
    p_refusal: float = field(
        default=0.15,
        metadata=field_meta("Вероятность отказа", "fraction", min_val=0.0, max_val=1.0, description="Вероятность отказа от товара при получении."),
    )
    p_retry: float = field(
        default=0.85,
        metadata=field_meta("Вероятность повторного визита", "fraction", min_val=0.0, max_val=1.0, description="Вероятность возвращения клиента после LEFT_NOT_READY."),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "K_q": int(self.K_q),
            "balk_gamma": float(self.balk_gamma),
            "queue_patience": self.queue_patience.to_dict(external_units=external_units),
            "delivery_patience": self.delivery_patience.to_dict(external_units=external_units),
            "wait_policy": self.wait_policy,
            "partial_policy": self.partial_policy,
            "p_fitting": float(self.p_fitting),
            "p_refusal": float(self.p_refusal),
            "p_retry": float(self.p_retry),
        }
        if external_units:
            out["eta_max_wait_min"] = float(self.eta_max_wait_sec) / SECONDS_PER_MINUTE
        else:
            out["eta_max_wait_sec"] = float(self.eta_max_wait_sec)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CustomerConfig:
        defaults = cls()
        return cls(
            K_q=int(data.get("K_q", defaults.K_q)),
            balk_gamma=float(data.get("balk_gamma", defaults.balk_gamma)),
            queue_patience=(
                DistConfig.from_dict(data["queue_patience"])
                if "queue_patience" in data and data["queue_patience"] is not None
                else defaults.queue_patience
            ),
            delivery_patience=(
                DistConfig.from_dict(data["delivery_patience"])
                if "delivery_patience" in data and data["delivery_patience"] is not None
                else defaults.delivery_patience
            ),
            wait_policy=str(data.get("wait_policy", defaults.wait_policy)),
            eta_max_wait_sec=_pick_time_sec(
                data,
                "eta_max_wait_sec",
                min_key="eta_max_wait_min",
                hour_key="eta_max_wait_hour",
                default=defaults.eta_max_wait_sec,
            ),
            partial_policy=str(data.get("partial_policy", defaults.partial_policy)),
            p_fitting=float(data.get("p_fitting", defaults.p_fitting)),
            p_refusal=float(data.get("p_refusal", defaults.p_refusal)),
            p_retry=float(data.get("p_retry", defaults.p_retry)),
        )


@dataclass
class ShiftInterval:
    """Single working shift interval within an operational day (in seconds from midnight)."""

    start_sec: float = field(
        default=9.0 * SECONDS_PER_HOUR,
        metadata=field_meta("Начало смены", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    end_sec: float = field(
        default=21.0 * SECONDS_PER_HOUR,
        metadata=field_meta("Конец смены", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    break_start_sec: float | None = field(
        default=None,
        metadata=field_meta("Начало перерыва", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    break_end_sec: float | None = field(
        default=None,
        metadata=field_meta("Конец перерыва", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        if external_units:
            return {
                "start_hour": float(self.start_sec) / SECONDS_PER_HOUR,
                "end_hour": float(self.end_sec) / SECONDS_PER_HOUR,
                "break_start_hour": (
                    None if self.break_start_sec is None else float(self.break_start_sec) / SECONDS_PER_HOUR
                ),
                "break_end_hour": (
                    None if self.break_end_sec is None else float(self.break_end_sec) / SECONDS_PER_HOUR
                ),
            }
        return {
            "start_sec": float(self.start_sec),
            "end_sec": float(self.end_sec),
            "break_start_sec": None if self.break_start_sec is None else float(self.break_start_sec),
            "break_end_sec": None if self.break_end_sec is None else float(self.break_end_sec),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShiftInterval:
        defaults = cls()
        return cls(
            start_sec=_pick_time_sec(data, "start_sec", hour_key="start_hour", default=defaults.start_sec),
            end_sec=_pick_time_sec(data, "end_sec", hour_key="end_hour", default=defaults.end_sec),
            break_start_sec=_pick_optional_time_sec(
                data, "break_start_sec", hour_key="break_start_hour", default=None
            ),
            break_end_sec=_pick_optional_time_sec(
                data, "break_end_sec", hour_key="break_end_hour", default=None
            ),
        )


@dataclass
class EmployeeConfig:
    """Configuration of a single interchangeable employee and their shift schedule."""

    emp_id: str = field(
        default="E1",
        metadata=field_meta("ID сотрудника", "str", description="Уникальный идентификатор сотрудника."),
    )
    name: str = field(
        default="Оператор 1",
        metadata=field_meta("Имя / роль", "str", description="Отображаемое имя сотрудника."),
    )
    shifts: list[ShiftInterval] = field(
        default_factory=lambda: [ShiftInterval()],
        metadata=field_meta("Смены", "list", description="Список интервалов смен в течение дня."),
    )
    weekdays: list[int] | None = field(
        default=None,
        metadata=field_meta("Рабочие дни (0..6)", "list", description="Дни недели работы сотрудника (None = ежедневно)."),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        return {
            "emp_id": self.emp_id,
            "name": self.name,
            "shifts": [s.to_dict(external_units=external_units) for s in self.shifts],
            "weekdays": None if self.weekdays is None else [int(d) for d in self.weekdays],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EmployeeConfig:
        defaults = cls()
        raw_shifts = data.get("shifts")
        shifts = (
            [ShiftInterval.from_dict(s) for s in raw_shifts]
            if raw_shifts is not None
            else list(defaults.shifts)
        )
        raw_weekdays = data.get("weekdays")
        return cls(
            emp_id=str(data.get("emp_id", defaults.emp_id)),
            name=str(data.get("name", defaults.name)),
            shifts=shifts,
            weekdays=None if raw_weekdays is None else [int(d) for d in raw_weekdays],
        )


def _default_employees() -> list[EmployeeConfig]:
    return [
        EmployeeConfig(
            emp_id="E1",
            name="Оператор 1",
            shifts=[ShiftInterval(start_sec=9.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR)],
        ),
        EmployeeConfig(
            emp_id="E2",
            name="Оператор 2",
            shifts=[ShiftInterval(start_sec=16.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR)],
        ),
    ]


@dataclass
class StaffConfig:
    """Staff pool, fitting rooms, and task dispatching policy configuration."""

    employees: list[EmployeeConfig] = field(
        default_factory=_default_employees,
        metadata=field_meta("Сотрудники", "list", description="Список сотрудников и графиков смен."),
    )
    break_policy: str = field(
        default="ignore",
        metadata=field_meta("Политика перерывов", "enum", choices=("ignore", "zero_cap"), description="ignore или технический перерыв c(t)=0."),
    )
    c_fitting: int = field(
        default=3,
        metadata=field_meta("Число кабинок примерки", "rooms", min_val=0, description="Ёмкость ресурса FittingRooms."),
    )
    lock_staff_on_fitting: bool = field(
        default=False,
        metadata=field_meta("Блокировать сотрудника на примерке", "bool", description="True — сотрудник ждёт окончания примерки."),
    )
    dispatch_policy: str = field(
        default="non_preemptive_steps",
        metadata=field_meta(
            "Дисциплина диспетчера",
            "enum",
            choices=("non_preemptive_steps", "aging", "preemptive_resume"),
            description="Приоритетная политика обслуживания очередей задач.",
        ),
    )
    aging_alpha: float = field(
        default=0.0,
        metadata=field_meta("Скорость старения alpha", "1/sec", min_val=0.0, description="Уменьшение эффективного приоритета в секунду ожидания."),
    )
    class_priorities: dict[int, int] = field(
        default_factory=lambda: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
        metadata=field_meta("Приоритеты классов 0..5", "dict", description="Соответствие {класс: базовый_приоритет} (меньше = важнее)."),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        return {
            "employees": [e.to_dict(external_units=external_units) for e in self.employees],
            "break_policy": self.break_policy,
            "c_fitting": int(self.c_fitting),
            "lock_staff_on_fitting": bool(self.lock_staff_on_fitting),
            "dispatch_policy": self.dispatch_policy,
            "aging_alpha": float(self.aging_alpha),
            "class_priorities": _serialize_int_map(self.class_priorities),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StaffConfig:
        defaults = cls()
        raw_emps = data.get("employees")
        employees = (
            [EmployeeConfig.from_dict(e) for e in raw_emps]
            if raw_emps is not None
            else list(defaults.employees)
        )
        raw_prios = data.get("class_priorities")
        class_priorities = (
            {int(k): int(v) for k, v in raw_prios.items()}
            if raw_prios is not None
            else dict(defaults.class_priorities)
        )
        return cls(
            employees=employees,
            break_policy=str(data.get("break_policy", defaults.break_policy)),
            c_fitting=int(data.get("c_fitting", defaults.c_fitting)),
            lock_staff_on_fitting=bool(data.get("lock_staff_on_fitting", defaults.lock_staff_on_fitting)),
            dispatch_policy=str(data.get("dispatch_policy", defaults.dispatch_policy)),
            aging_alpha=float(data.get("aging_alpha", defaults.aging_alpha)),
            class_priorities=class_priorities,
        )


@dataclass
class FlightSchedule:
    """Scheduled delivery or outbound flight entry (times in seconds from midnight)."""

    flight_id: str = field(
        default="F1",
        metadata=field_meta("ID рейса", "str", description="Идентификатор планового рейса."),
    )
    arrival_sec: float = field(
        default=10.0 * SECONDS_PER_HOUR,
        metadata=field_meta("Плановое время прибытия", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    cutoff_sec: float = field(
        default=8.0 * SECONDS_PER_HOUR,
        metadata=field_meta("Порог cut-off", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    is_outbound: bool = field(
        default=False,
        metadata=field_meta("Обратный рейс", "bool", description="Признак обратного рейса (вывоз возвратов)."),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        if external_units:
            return {
                "flight_id": self.flight_id,
                "arrival_hour": float(self.arrival_sec) / SECONDS_PER_HOUR,
                "cutoff_hour": float(self.cutoff_sec) / SECONDS_PER_HOUR,
                "is_outbound": bool(self.is_outbound),
            }
        return {
            "flight_id": self.flight_id,
            "arrival_sec": float(self.arrival_sec),
            "cutoff_sec": float(self.cutoff_sec),
            "is_outbound": bool(self.is_outbound),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlightSchedule:
        defaults = cls()
        return cls(
            flight_id=str(data.get("flight_id", defaults.flight_id)),
            arrival_sec=_pick_time_sec(
                data, "arrival_sec", hour_key="arrival_hour", default=defaults.arrival_sec
            ),
            cutoff_sec=_pick_time_sec(
                data, "cutoff_sec", hour_key="cutoff_hour", default=defaults.cutoff_sec
            ),
            is_outbound=bool(data.get("is_outbound", defaults.is_outbound)),
        )


def _default_flights() -> list[FlightSchedule]:
    return [
        FlightSchedule(
            flight_id="F1",
            arrival_sec=10.0 * SECONDS_PER_HOUR,
            cutoff_sec=8.0 * SECONDS_PER_HOUR,
            is_outbound=False,
        ),
        FlightSchedule(
            flight_id="F2",
            arrival_sec=17.5 * SECONDS_PER_HOUR,
            cutoff_sec=15.0 * SECONDS_PER_HOUR,
            is_outbound=False,
        ),
    ]


def _default_delay_dist() -> DistConfig:
    return DistConfig(
        family="mix",
        mean=351.0,
        scv=2.0,
        mix_components=[
            {"weight": 0.95, "family": "normal_pos", "mean": 180.0, "scv": 0.5, "params": {"sd": 120.0}},
            {"weight": 0.05, "family": "gamma", "mean": 3600.0, "scv": 0.5},
        ],
    )


@dataclass
class LogisticsConfig:
    """Flight schedule, storage capacity, overflow policy, and shelf retention parameters."""

    flights: list[FlightSchedule] = field(
        default_factory=_default_flights,
        metadata=field_meta("Расписание прямых рейсов", "list", description="Список плановых доставок со склада."),
    )
    outbound_arrival_sec: float = field(
        default=20.0 * SECONDS_PER_HOUR,
        metadata=field_meta("Время обратного рейса", "sec", min_val=0.0, max_val=SECONDS_PER_DAY, display_unit="hour"),
    )
    delay_dist: DistConfig = field(
        default_factory=_default_delay_dist,
        metadata=field_meta("Распределение задержки рейса", "DistConfig", description="Смесь Normal^+ + редкий хвост (сек)."),
    )
    p_cancel: float = field(
        default=0.01,
        metadata=field_meta("Вероятность отмены рейса", "fraction", min_val=0.0, max_val=1.0),
    )
    K_s: int = field(
        default=550,
        metadata=field_meta("Ёмкость полок K_s", "parcels", min_val=1, description="Число адресных ячеек хранения."),
    )
    K_ret: int = field(
        default=80,
        metadata=field_meta("Ёмкость зоны возвратов K_ret", "parcels", min_val=0, description="Лимит зоны возвратов."),
    )
    return_uses_shelf: bool = field(
        default=False,
        metadata=field_meta("Возвраты занимают полки K_s", "bool", description="Учитывать ли возвраты в лимите K_s."),
    )
    overflow_policy: str = field(
        default="BLOCK",
        metadata=field_meta(
            "Политика переполнения склада",
            "enum",
            choices=("BLOCK", "PARTIAL", "OVERFLOW_ZONE"),
            description="Действие при попытке размещения при I_shelf >= K_s.",
        ),
    )
    k_ovf: float = field(
        default=1.5,
        metadata=field_meta("Замедление поиска в резерве k_ovf", "multiplier", min_val=1.0, description="Коэффициент поиска для OVERFLOW_ZONE."),
    )
    search_beta: float = field(
        default=0.0,
        metadata=field_meta("Коэффициент заполненности search_beta", "dimensionless", min_val=0.0, description="Множитель поиска 1 + beta*ln(1+N_shelf)."),
    )
    T_store_sec: float = field(
        default=7.0 * SECONDS_PER_DAY,
        metadata=field_meta("Срок хранения T_store", "sec", min_val=0.0, display_unit="days", description="Макс. срок хранения заказа на ПВЗ."),
    )
    notify_at: str = field(
        default="shelve",
        metadata=field_meta("Момент уведомления notify_at", "enum", choices=("scan", "shelve"), description="Когда активируется ready_event."),
    )
    hot_pick: bool = field(
        default=False,
        metadata=field_meta("Горячая выдача с дока", "bool", description="Разрешить поиск и выдачу посылки из AT_DOCK."),
    )
    hot_pick_penalty_sec: float = field(
        default=60.0,
        metadata=field_meta("Штраф горячей выдачи", "sec", min_val=0.0, description="Дополнительное время поиска в неразобранной партии."),
    )
    initial_stock_mode: str = field(
        default="little",
        metadata=field_meta("Начальный запас склада", "enum", choices=("empty", "little", "fixed"), description="Стратегия инициализации склада при t=0."),
    )
    initial_stock_count: int = field(
        default=0,
        metadata=field_meta("Фиксированный начальный запас", "parcels", min_val=0, description="Число посылок при initial_stock_mode=fixed."),
    )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "flights": [f.to_dict(external_units=external_units) for f in self.flights],
            "delay_dist": self.delay_dist.to_dict(external_units=external_units),
            "p_cancel": float(self.p_cancel),
            "K_s": int(self.K_s),
            "K_ret": int(self.K_ret),
            "return_uses_shelf": bool(self.return_uses_shelf),
            "overflow_policy": self.overflow_policy,
            "k_ovf": float(self.k_ovf),
            "search_beta": float(self.search_beta),
            "notify_at": self.notify_at,
            "hot_pick": bool(self.hot_pick),
            "hot_pick_penalty_sec": float(self.hot_pick_penalty_sec),
            "initial_stock_mode": self.initial_stock_mode,
            "initial_stock_count": int(self.initial_stock_count),
        }
        if external_units:
            out["outbound_arrival_hour"] = float(self.outbound_arrival_sec) / SECONDS_PER_HOUR
            out["T_store_days"] = float(self.T_store_sec) / SECONDS_PER_DAY
        else:
            out["outbound_arrival_sec"] = float(self.outbound_arrival_sec)
            out["T_store_sec"] = float(self.T_store_sec)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LogisticsConfig:
        defaults = cls()
        raw_flights = data.get("flights")
        flights = (
            [FlightSchedule.from_dict(f) for f in raw_flights]
            if raw_flights is not None
            else list(defaults.flights)
        )
        return cls(
            flights=flights,
            outbound_arrival_sec=_pick_time_sec(
                data,
                "outbound_arrival_sec",
                hour_key="outbound_arrival_hour",
                default=defaults.outbound_arrival_sec,
            ),
            delay_dist=(
                DistConfig.from_dict(data["delay_dist"])
                if "delay_dist" in data and data["delay_dist"] is not None
                else defaults.delay_dist
            ),
            p_cancel=float(data.get("p_cancel", defaults.p_cancel)),
            K_s=int(data.get("K_s", defaults.K_s)),
            K_ret=int(data.get("K_ret", defaults.K_ret)),
            return_uses_shelf=bool(data.get("return_uses_shelf", defaults.return_uses_shelf)),
            overflow_policy=str(data.get("overflow_policy", defaults.overflow_policy)),
            k_ovf=float(data.get("k_ovf", defaults.k_ovf)),
            search_beta=float(data.get("search_beta", defaults.search_beta)),
            T_store_sec=_pick_time_sec(
                data,
                "T_store_sec",
                day_key="T_store_days",
                hour_key="T_store_hour",
                default=defaults.T_store_sec,
            ),
            notify_at=str(data.get("notify_at", defaults.notify_at)),
            hot_pick=bool(data.get("hot_pick", defaults.hot_pick)),
            hot_pick_penalty_sec=_pick_time_sec(
                data,
                "hot_pick_penalty_sec",
                min_key="hot_pick_penalty_min",
                default=defaults.hot_pick_penalty_sec,
            ),
            initial_stock_mode=str(data.get("initial_stock_mode", defaults.initial_stock_mode)),
            initial_stock_count=int(data.get("initial_stock_count", defaults.initial_stock_count)),
        )


@dataclass
class ScenarioConfig:
    """Single source of truth for a PVZ simulation scenario (core units: seconds)."""

    name: str = field(
        default="default_ozon",
        metadata=field_meta("Название сценария", "str", description="Имя пресета или эксперимента."),
    )
    general: GeneralConfig = field(
        default_factory=GeneralConfig,
        metadata=field_meta("Общие настройки", "section", description="Режим, горизонт и часы работы."),
    )
    arrivals: ArrivalsConfig = field(
        default_factory=ArrivalsConfig,
        metadata=field_meta("Потоки прибытия", "section", description="NHPP-профили, Кокс, лаги визита."),
    )
    operations: OperationsConfig = field(
        default_factory=OperationsConfig,
        metadata=field_meta("Длительности операций", "section", description="Каталог распределений длительностей."),
    )
    customer: CustomerConfig = field(
        default_factory=CustomerConfig,
        metadata=field_meta("Поведение клиентов", "section", description="Очередь, балкинг, терпение, примерка."),
    )
    staff: StaffConfig = field(
        default_factory=StaffConfig,
        metadata=field_meta("Персонал и приоритеты", "section", description="Смены, кабинки и политика диспетчера."),
    )
    logistics: LogisticsConfig = field(
        default_factory=LogisticsConfig,
        metadata=field_meta("Логистика и склад", "section", description="Рейсы, ёмкости K_s/K_ret, срок хранения."),
    )

    @classmethod
    def default_ozon(cls) -> ScenarioConfig:
        """Return the baseline Ozon PVZ preset parameterized from SMO.md (0.4, 1.2, 2.1)."""
        return cls(
            name="default_ozon",
            general=GeneralConfig(),
            arrivals=ArrivalsConfig(),
            operations=OperationsConfig(),
            customer=CustomerConfig(),
            staff=StaffConfig(),
            logistics=LogisticsConfig(),
        )

    def to_dict(self, *, external_units: bool = False) -> dict[str, Any]:
        """Serialize configuration to a plain dict (internal seconds by default)."""
        return {
            "schema_version": 1,
            "units": "external" if external_units else "internal_sec",
            "name": self.name,
            "general": self.general.to_dict(external_units=external_units),
            "arrivals": self.arrivals.to_dict(external_units=external_units),
            "operations": self.operations.to_dict(external_units=external_units),
            "customer": self.customer.to_dict(external_units=external_units),
            "staff": self.staff.to_dict(external_units=external_units),
            "logistics": self.logistics.to_dict(external_units=external_units),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenarioConfig:
        """Construct ScenarioConfig from either internal `to_dict()` or external JSON dict."""
        return cls(
            name=str(data.get("name", "default_ozon")),
            general=GeneralConfig.from_dict(data.get("general", {})),
            arrivals=ArrivalsConfig.from_dict(data.get("arrivals", {})),
            operations=OperationsConfig.from_dict(data.get("operations", {})),
            customer=CustomerConfig.from_dict(data.get("customer", {})),
            staff=StaffConfig.from_dict(data.get("staff", {})),
            logistics=LogisticsConfig.from_dict(data.get("logistics", {})),
        )

    def to_json(
        self,
        path: str | Path | None = None,
        *,
        indent: int = 2,
        external_units: bool = True,
    ) -> str:
        """Serialize config to JSON string (with external units by default) and optionally write file."""
        payload = self.to_dict(external_units=external_units)
        text = json.dumps(payload, indent=indent, ensure_ascii=False)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> ScenarioConfig:
        """Load ScenarioConfig from a JSON string or a path to a JSON file."""
        if isinstance(source, Path):
            raw_text = source.read_text(encoding="utf-8")
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw_text = source
            else:
                raw_text = Path(source).read_text(encoding="utf-8")
        else:
            raise TypeError(f"source must be str or Path, got {type(source).__name__}")
        data = json.loads(raw_text)
        if not isinstance(data, Mapping):
            raise ValueError("ScenarioConfig JSON root must be a JSON object")
        return cls.from_dict(data)
