"""Поиск площадки и служебные операции посадочного автопилота Luna-16.

Математическая модель движения находится в ``mun_landing_autopilot.py``.
Здесь собраны работа с деталями KSP, выбор освещённого участка и проверки.
"""

from __future__ import annotations

import math
import time
import csv
import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp


MIN_ORBIT_ALTITUDE = 15_000.0
MAX_ORBIT_ALTITUDE = 120_000.0
MIN_SUN_ELEVATION = 35.0
PREFERRED_TERRAIN_VARIATION = 35.0
SITE_SAMPLE_RADIUS_DEG = 0.35
SITE_SEARCH_STEP = 10.0
SITE_LEAD_TIME = 180.0
MAX_SITE_SLOPE_DEG = 6.0
SITE_FOOTPRINT_RADIUS_M = 1500.0
MIN_ELECTRIC_CHARGE = 25.0
POODLE_SEPARATION_FORCE_PERCENT = 20.0
POODLE_CLEARANCE_DISTANCE = 5.0
POODLE_CLEARANCE_TIMEOUT = 8.0


class LandingTelemetry:
    """Пассивная запись исследуемого участка в отдельный каталог каждого запуска."""

    def __init__(self, space_center, vessel, body, engines, settings):
        self.space_center, self.vessel, self.body = space_center, vessel, body
        self.frame = body.non_rotating_reference_frame
        self.surface_frame = body.reference_frame
        parent = Path(__file__).resolve().parents[1] / "telemetry"
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(
            prefix=datetime.now().strftime("landing_%Y%m%d_%H%M%S_"), dir=parent
        ))
        self.metadata = {
            "schema_version": 2,
            "start_event": "after_poodle_clearance_and_final_alignment",
            "time_basis": "KSP UT seconds; t = ut_begin - initial.ut_begin",
            "sampling": "sequential RPC reads bracketed by ut_begin and ut_end; nominal 0.25 UT s",
            "frames": {"inertial": "body.non_rotating_reference_frame",
                       "surface": "body.reference_frame"},
            "units": "SI; LiquidFuel and Oxidizer in KSP resource units",
            "vessel": vessel.name, "body": body.name,
            "dry_mass_kg": vessel.dry_mass,
            "radius_m": body.equatorial_radius,
            "mu_m3_s2": body.gravitational_parameter,
            "surface_gravity_m_s2": body.surface_gravity,
            "rotation_period_s": body.rotational_period,
            "body_angular_velocity_inertial_rad_s": body.angular_velocity(self.frame),
            "engines": [{"name": e.part.name,
                         "max_vacuum_thrust_n": e.max_vacuum_thrust,
                         "vacuum_specific_impulse_s": e.vacuum_specific_impulse}
                        for e in engines],
            "settings": settings, "events": [], "status": "recording",
            "site_prediction": {"method": "numerical_retrograde_descent",
                                "footprint_radius_m": SITE_FOOTPRINT_RADIUS_M,
                                "maximum_estimated_slope_deg": MAX_SITE_SLOPE_DEG,
                                "assumptions": "instant attitude, spherical constant-height terrain, 8 s separation"},
        }
        self.origin_ut = None
        self.last_ut = float("-inf")
        self.file = None

    def __enter__(self):
        self.file = (self.directory / "flight.csv").open("w", encoding="utf-8", newline="")
        try:
            self.commands_file = (self.directory / "commands.csv").open("w", encoding="utf-8", newline="")
        except BaseException:
            self.file.close()
            raise
        self.commands = csv.writer(self.commands_file)
        self.commands.writerow(["ut", "t_s", "throttle_command", "height_m",
                                "vertical_speed_m_s", "horizontal_speed_m_s",
                                "ignition_altitude_m"])
        self.writer = None
        try:
            self.sample(event="initial")
        except BaseException:
            self.file.close()
            self.commands_file.close()
            raise
        print(f"Начальные условия записаны, t=0. Данные: {self.directory}")
        return self

    def sample(self, event=""):
        ut = self.space_center.ut
        if not event and ut - self.last_ut < 0.25:
            return None
        if self.origin_ut is None:
            self.origin_ut = ut
        vessel = self.vessel
        flight = vessel.flight(self.surface_frame)
        row = {"ut_begin": ut, "t_s": ut - self.origin_ut, "event": event,
               "wall_time_iso": datetime.now().astimezone().isoformat(),
               "rails_warp_factor": self.space_center.rails_warp_factor,
               "physics_warp_factor": self.space_center.physics_warp_factor,
               "surface_altitude_m": flight.surface_altitude,
               "mean_altitude_m": flight.mean_altitude,
               "latitude_deg": flight.latitude, "longitude_deg": flight.longitude,
               "mass_kg": vessel.mass, "thrust_n": vessel.thrust,
               "available_thrust_n": vessel.available_thrust,
               "throttle_at_sample": vessel.control.throttle,
               "liquid_fuel_units": vessel.resources.amount("LiquidFuel"),
               "oxidizer_units": vessel.resources.amount("Oxidizer"),
               "situation": str(vessel.situation)}
        for label, vector in (
            ("position_inertial_m", vessel.position(self.frame)),
            ("velocity_inertial_m_s", vessel.velocity(self.frame)),
            ("position_surface_m", vessel.position(self.surface_frame)),
            ("velocity_surface_m_s", vessel.velocity(self.surface_frame)),
            ("direction_inertial", vessel.direction(self.frame)),
        ):
            row.update({f"{label}_{axis}": value for axis, value in zip("xyz", vector)})
        row["ut_end"] = self.space_center.ut
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()
        self.commands_file.flush()
        self.last_ut = ut
        if event:
            self.metadata["events"].append(dict(row))
            if event == "initial":
                self.metadata["initial"] = dict(row)
            self._save_metadata()
        return row

    def command(self, throttle, height, vertical_speed, horizontal_speed, ignition_altitude):
        """Сохраняет каждое решение регулятора отдельно от редких подробных замеров."""
        ut = self.space_center.ut
        self.commands.writerow([ut, ut - self.origin_ut, throttle, height,
                                vertical_speed, horizontal_speed, ignition_altitude])

    def _save_metadata(self):
        path = self.directory / "conditions.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def observe_touchdown(self, timeout=60.0):
        """Наблюдает касание после окончания управления, не посылая команд кораблю."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            situation = self.vessel.situation
            if situation in (self.space_center.VesselSituation.landed,
                             self.space_center.VesselSituation.splashed):
                if not any(e["event"] == "touchdown" for e in self.metadata["events"]):
                    row = self.sample(event="touchdown")
                    print(f"Касание подтверждено: t={row['t_s']:.2f} с от контрольной точки.")
                return
            self.sample()
            time.sleep(0.1)
        self.sample(event="touchdown_not_confirmed")
        print("Внимание: касание за время наблюдения не подтверждено; данные сохранены.")

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.metadata["status"] = "interrupted" if exc_type else "finished"
            self.metadata["error"] = str(exc_value) if exc_type else None
            self._save_metadata()
        finally:
            self.file.close()
            self.commands_file.close()


_landing_telemetry = None


def start_landing_telemetry(space_center, vessel, engines, configuration):
    global _landing_telemetry
    telemetry = None
    try:
        names = {
            "descent_speed_profile": "DESCENT_SPEED_PROFILE",
            "descent_burn_margin": "DESCENT_BURN_MARGIN",
            "descent_burn_buffer_m": "DESCENT_BURN_BUFFER",
            "touchdown_altitude_m": "TOUCHDOWN_ALTITUDE",
            "touchdown_vertical_speed_m_s": "TOUCHDOWN_SPEED",
            "touchdown_horizontal_speed_m_s": "TOUCHDOWN_HORIZONTAL_SPEED",
        }
        settings = {key: configuration[name] for key, name in names.items()}
        telemetry = LandingTelemetry(space_center, vessel, vessel.orbit.body, engines, settings)
        source = Path(configuration["__file__"]).resolve()
        code = telemetry.directory / "code"
        code.mkdir()
        for path in (source, Path(__file__).resolve()):
            (code / path.name).write_bytes(path.read_bytes())
        telemetry.__enter__()
        _landing_telemetry = telemetry
    except Exception as error:
        if telemetry is not None:
            for name in ("file", "commands_file"):
                file = getattr(telemetry, name, None)
                if file is not None:
                    file.close()
        _landing_telemetry = None
        print(f"Запись телеметрии недоступна: {error}")


def record_landing_telemetry(throttle=None, height=None, vertical_speed=None,
                             horizontal_speed=None, ignition_altitude=None):
    telemetry = _landing_telemetry
    if telemetry is None:
        return
    try:
        if throttle is not None:
            telemetry.command(throttle, height, vertical_speed, horizontal_speed, ignition_altitude)
        telemetry.sample()
    except Exception as error:
        finish_landing_telemetry(error)
        print(f"Запись телеметрии остановлена: {error}")


def finish_landing_telemetry(error=None):
    global _landing_telemetry
    telemetry, _landing_telemetry = _landing_telemetry, None
    if telemetry is None:
        return
    failure = error
    try:
        if failure is None:
            telemetry.sample(event="control_stopped")
            telemetry.observe_touchdown()
            telemetry.sample(event="observation_end")
    except Exception as observed_error:
        failure = observed_error
        print(f"Наблюдение касания остановлено: {observed_error}")
    finally:
        try:
            telemetry.__exit__(type(failure) if failure is not None else None, failure, None)
        except Exception as save_error:
            print(f"Не удалось завершить запись телеметрии: {save_error}")


def _clamp(value: float, lower: float, upper: float) -> float:
    """Ограничение, используемое только геометрией поиска площадки."""
    return max(lower, min(upper, value))


def _length(vector) -> float:
    return math.sqrt(sum(component * component for component in vector))


def _normalized(vector):
    length = _length(vector)
    if length <= 0.0:
        raise RuntimeError("Не удалось определить направление в пространстве.")
    return tuple(component / length for component in vector)


def electric_charge(vessel) -> tuple[float, float]:
    resources = vessel.resources
    return resources.amount("ElectricCharge"), resources.max("ElectricCharge")


def engines_with_name(vessel, name_fragment: str):
    fragment = name_fragment.lower()
    return [e for e in vessel.parts.engines if fragment in e.part.name.lower()]


def subtree_contains(part, name_fragment: str) -> bool:
    fragment = name_fragment.lower()
    pending = [part]
    while pending:
        current = pending.pop()
        if fragment in current.name.lower():
            return True
        pending.extend(current.children)
    return False


def find_poodle_separator(vessel):
    """Находит разделитель между аппаратом и пустой орбитальной ступенью."""
    candidates = []
    for part in vessel.parts.all:
        try:
            decoupler = part.decoupler
        except RuntimeError:
            continue
        if (
            decoupler is not None
            and subtree_contains(part, "liquidEngine2-2")
            and not subtree_contains(part, "liquidEngineMainsail")
        ):
            candidates.append(decoupler)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Разделитель ступени Poodle найден неоднозначно: {len(candidates)}."
        )
    return candidates[0]


def sun_elevation(conn, body, latitude: float, longitude: float) -> float:
    """Возвращает высоту Солнца над местным горизонтом в градусах."""
    frame = body.non_rotating_reference_frame
    site = body.surface_position(latitude, longitude, frame)
    sun = conn.space_center.bodies["Sun"].position(frame)
    normal = _normalized(site)
    direction_to_sun = _normalized(tuple(s - p for s, p in zip(sun, site)))
    sine = _clamp(
        sum(a * b for a, b in zip(normal, direction_to_sun)), -1.0, 1.0
    )
    return math.degrees(math.asin(sine))


def terrain_variation(body, latitude: float, longitude: float) -> float:
    """Измеряет перепад высот на сетке 5 на 5 вокруг точки посадки."""
    delta = SITE_SAMPLE_RADIUS_DEG
    offsets = (-delta, -delta / 2.0, 0.0, delta / 2.0, delta)
    heights = [
        body.surface_height(
            _clamp(latitude + dlat, -89.8, 89.8),
            (longitude + dlon + 180.0) % 360.0 - 180.0,
        )
        for dlat in offsets
        for dlon in offsets
    ]
    return max(heights) - min(heights)


def prediction_inputs(vessel):
    """Снимает параметры ступеней; не включает двигатели и не меняет корабль."""
    pending = [find_poodle_separator(vessel).part]
    removed = []
    while pending:
        part = pending.pop()
        removed.append(part)
        pending.extend(part.children)
    amounts = [sum(p.resources.amount(n) for p in removed if p.resources.has_resource(n))
               for n in ('LiquidFuel', 'Oxidizer')]
    fuel = min(amounts[0] / 0.9, amounts[1] / 1.1) * 10.0
    stage_mass = sum(p.mass for p in removed)
    poodle = engines_with_name(vessel, 'liquidEngine2-2')[0]
    engines = engines_with_name(vessel, 'smallRadialEngine')
    thrust = sum(e.max_vacuum_thrust for e in engines)
    isp = thrust / sum(e.max_vacuum_thrust / e.vacuum_specific_impulse for e in engines)
    body = vessel.orbit.body
    return dict(mass=vessel.mass, dry_mass=vessel.dry_mass - (stage_mass - fuel),
                poodle_mass=stage_mass, poodle_fuel=fuel,
                poodle_thrust=poodle.max_vacuum_thrust, poodle_isp=poodle.vacuum_specific_impulse,
                landing_thrust=thrust, landing_isp=isp, radius=body.equatorial_radius,
                mu=body.gravitational_parameter, gravity=body.surface_gravity,
                omega=body.angular_velocity(body.non_rotating_reference_frame))


def rotated(vector, axis, angle):
    """Формула Родрига для поворота точки вместе с вращением небесного тела."""
    size = _length(axis)
    if size == 0: return tuple(vector)
    k = tuple(x / size for x in axis)
    cross = (k[1]*vector[2]-k[2]*vector[1], k[2]*vector[0]-k[0]*vector[2],
             k[0]*vector[1]-k[1]*vector[0])
    dot = sum(x*y for x, y in zip(k, vector))
    return tuple(x*math.cos(angle)+c*math.sin(angle)+a*dot*(1-math.cos(angle))
                 for x, c, a in zip(vector, cross, k))


def landing_terrain(body, latitude, longitude):
    """Проверяет уклон на сетке вокруг касания и мелком кресте 25/100 м."""
    spacing = SITE_FOOTPRINT_RADIUS_M / 2.0
    def height(north, east):
        lat = latitude + math.degrees(north / body.equatorial_radius)
        lon = longitude + math.degrees(east / (body.equatorial_radius * max(.05, math.cos(math.radians(latitude)))))
        return body.surface_height(_clamp(lat, -89.8, 89.8), (lon+180) % 360-180)
    grid = [[height(i*spacing, j*spacing) for j in range(-2, 3)] for i in range(-2, 3)]
    grades = []
    # Обе компоненты градиента учитываются вместе, включая диагональные склоны.
    for i in range(4):
        for j in range(4):
            for corner in (0, 1):
                grades.append(math.hypot(grid[i+1][j+corner]-grid[i][j+corner],
                                         grid[i+corner][j+1]-grid[i+corner][j]) / spacing)
    center = grid[2][2]
    for d in (25.0, 100.0):
        north = max(abs(height(d,0)-center), abs(height(-d,0)-center)) / d
        east = max(abs(height(0,d)-center), abs(height(0,-d)-center)) / d
        grades.append(math.hypot(north, east))
    return max(max(row) for row in grid)-min(min(row) for row in grid), math.degrees(math.atan(max(grades)))


def _predict_touchdown(position, velocity, model, terrain_height, step=0.5,
                       separation_delay=8.0, start_phase="poodle"):
    r, v = tuple(position), tuple(velocity)
    mass, fuel = model['mass'], model['poodle_fuel']
    phase, delay, t = start_phase, separation_delay, 0.0
    profile = ((15000.0, -85.0), (8000.0, -65.0), (4000.0, -45.0),
               (2000.0, -30.0), (800.0, -18.0), (300.0, -10.0),
               (100.0, -6.0), (30.0, -3.0))
    for _ in range(math.ceil(1800.0 / step)):
        radius = _length(r)
        height = radius - model['radius'] - terrain_height
        up = tuple(x / radius for x in r)
        omega = model['omega']
        rotation = (omega[1]*r[2]-omega[2]*r[1],
                    omega[2]*r[0]-omega[0]*r[2],
                    omega[0]*r[1]-omega[1]*r[0])
        surface_velocity = tuple(x-y for x, y in zip(v, rotation))
        speed = _length(surface_velocity)
        vr = sum(x*y for x, y in zip(surface_velocity, up))
        vh = _length(tuple(x-vr*y for x, y in zip(surface_velocity, up)))
        if height <= 4.0 and vr < 0:
            return r, t
        if phase == 'poodle' and (fuel <= 0 or speed <= 5.0 or height < 8000):
            mass -= model['poodle_mass'] - (model['poodle_fuel'] - fuel)
            phase = 'separation'
        target = next((value for boundary, value in profile if height > boundary), -0.8)
        acceleration = max(0.1, model['landing_thrust']/max(mass, 1.0)-model['gravity'])
        distance = max(0.0, max(0.0, -vr)**2+vh**2-max(0.0, -target)**2)/(2*acceleration)
        ignition = distance*1.12+100.0
        if height > ignition and height > 300:
            throttle = 0.0
        elif vr < target-2.0 or vh > 2.0:
            throttle = 1.0
        else:
            throttle = _clamp(mass*max(0.0, model['gravity']+target-vr)
                              /max(model['landing_thrust'], 1.0), 0.0, 1.0)
        if phase == 'poodle':
            thrust, isp = model['poodle_thrust'], model['poodle_isp']
            thrust = min(thrust, fuel*isp*9.80665/step)
        elif phase == 'separation':
            thrust, isp = 0.0, model['landing_isp']
            delay -= step
            if delay <= 0:
                phase = 'landing'
        else:
            thrust, isp = throttle*model['landing_thrust'], model['landing_isp']
            if height < 25 and vr < -5:
                thrust = model['landing_thrust']
        direction = tuple(-x/speed for x in surface_velocity) if speed > 0.1 else up
        acceleration = tuple(-model['mu']*x/radius**3+thrust/mass*n
                             for x, n in zip(r, direction))
        r = tuple(x+u*step+0.5*a*step**2 for x, u, a in zip(r, v, acceleration))
        v = tuple(u+a*step for u, a in zip(v, acceleration))
        consumed = thrust*step/(isp*9.80665)
        mass -= consumed
        if phase == 'poodle':
            fuel -= consumed
        if mass <= model['dry_mass']:
            raise RuntimeError('Прогноз: недостаточно топлива.')
        t += step
    raise RuntimeError('Прогноз не достиг поверхности за 30 игровых минут.')


def find_landing_site(conn, vessel, predictor=None):
    """Выбирает время торможения по прогнозу касания, а не точке под орбитой."""
    if predictor is None:
        predictor = _predict_touchdown
    body = vessel.orbit.body
    frame = body.non_rotating_reference_frame
    model = prediction_inputs(vessel)
    now = conn.space_center.ut
    period = vessel.orbit.period
    if not math.isfinite(period) or period <= 0.0:
        raise RuntimeError("Не удалось определить период орбиты Муны.")

    best = None
    best_rejected_slope = float('inf')
    end_ut = now + min(period * 1.25, 12_000.0)
    shortlist = []
    def search_times():
        candidate = now + SITE_LEAD_TIME
        while candidate <= end_ut:
            yield candidate
            candidate += SITE_SEARCH_STEP
        print('Уточняю 8 лучших окон с шагом 1 с...')
        seeds = sorted(shortlist)[:8]
        for seed in seeds:
            for offset in range(-9, 10):
                candidate = seed[3] + offset
                if now + SITE_LEAD_TIME <= candidate <= end_ut:
                    yield candidate
    checked = 0
    visited = set()
    print('Считаю места касания после Poodle и посадочного торможения...')
    for candidate_ut in search_times():
        if candidate_ut in visited: continue
        visited.add(candidate_ut)
        position = vessel.orbit.position_at(candidate_ut, frame)
        velocity = vessel.orbit.velocity_at(candidate_ut, frame)
        height = 0.0
        residual = float('inf')
        for _ in range(3):
            impact, elapsed = predictor(position, velocity, model, height)
            # Приводим прогноз к ориентации поверхности на момент касания.
            reference = rotated(impact, model['omega'], -_length(model['omega']) * (candidate_ut+elapsed-conn.space_center.ut))
            latitude = body.latitude_at_position(reference, frame)
            longitude = body.longitude_at_position(reference, frame)
            new_height = body.surface_height(latitude, longitude)
            residual = abs(new_height-height)
            if residual < 10: break
            height = new_height
        if residual > 100:
            continue
        illumination = sun_elevation(conn, body, latitude, longitude)
        if illumination >= MIN_SUN_ELEVATION:
            variation, slope = landing_terrain(body, latitude, longitude)
            best_rejected_slope = min(best_rejected_slope, slope)
            candidate = (
                slope,
                variation,
                -illumination,
                candidate_ut,
                latitude,
                longitude,
                illumination,
            )
            shortlist.append(candidate)
            if slope <= MAX_SITE_SLOPE_DEG and (best is None or candidate < best):
                best = candidate
        checked += 1
        if checked % 20 == 0: print(f'Проверено времён начала торможения: {checked}.')

    if best is None:
        raise RuntimeError(
            f"Не найден светлый участок с прогнозируемым уклоном до {MAX_SITE_SLOPE_DEG:.1f}°. "
            f"Лучший оценённый уклон: {best_rejected_slope:.2f}°. "
            "Посадка не начата: требуется другая трасса или более широкий поиск."
        )
    slope, variation, _, site_ut, latitude, longitude, illumination = best
    # Проверяем, что ошибка шага и разброс времени отделения укладываются
    # в проверенную область, вместо обещания точного попадания в одну точку.
    position = vessel.orbit.position_at(site_ut, frame)
    velocity = vessel.orbit.velocity_at(site_ut, frame)
    height = body.surface_height(latitude, longitude)
    predictions = []
    for step, delay in ((.5, 8.), (.25, 8.), (.5, 4.), (.5, 12.)):
        impact, elapsed = predictor(position, velocity, model, height,
                                    step=step, separation_delay=delay)
        predictions.append(_normalized(rotated(impact, model['omega'],
                           -_length(model['omega'])*(site_ut+elapsed-now))))
    spread = max(body.equatorial_radius * math.acos(_clamp(sum(a*b for a,b in zip(predictions[0],p)), -1, 1))
                 for p in predictions[1:])
    if spread > SITE_FOOTPRINT_RADIUS_M / 2:
        raise RuntimeError(f'Прогноз слишком чувствителен к времени отделения: {spread:.0f} м. Посадка не начата.')
    if site_ut < conn.space_center.ut + 90:
        raise RuntimeError('Окно торможения прошло за время поиска. Повторите поиск.')
    print(f'Прогноз площадки: максимальный оценённый уклон {slope:.2f}°, область ±1,5 км.')
    return site_ut, latitude, longitude, illumination, variation


def stop_time_warp(space_center):
    space_center.rails_warp_factor = 0
    space_center.physics_warp_factor = 0


def wait_for_descent_window(space_center, vessel, target_ut):
    """Пропускает ожидание до 20 с перед торможением. Запись включают уже здесь."""
    vessel.control.throttle = 0.0
    print('Перематываю ожидание до 20 секунд перед торможением.')
    space_center.warp_to(max(space_center.ut, target_ut - 20.0))
    stop_time_warp(space_center)
    if space_center.ut > target_ut + 2.0:
        raise RuntimeError('Окно торможения пропущено. Загрузите сохранение.')
    while space_center.ut < target_ut:
        time.sleep(0.05)


def update_coast_warp(space_center, vessel, height, vertical_speed, ignition):
    """До 5x только далеко от торможения; после снятия нужен свежий замер."""
    safe = (height > 5000 and height > ignition + max(3000, abs(vertical_speed)*25)
            and vessel.control.throttle < .001 and vessel.thrust < 1)
    if safe:
        record_landing_telemetry()
        if space_center.rails_warp_factor != 1:
            space_center.rails_warp_factor = 1
        return True
    if space_center.rails_warp_factor or space_center.physics_warp_factor:
        stop_time_warp(space_center)
        return True
    return False


def wait_for_lander(space_center, timeout: float = 10.0):
    """Ждёт устойчивого появления отделившегося посадочного модуля."""
    deadline = time.monotonic() + timeout
    stable_reads = 0
    while time.monotonic() < deadline:
        try:
            candidate = space_center.active_vessel
            if candidate is None:
                stable_reads = 0
                time.sleep(0.1)
                continue
            landing_engines = engines_with_name(candidate, "smallRadialEngine")
            poodle_engines = engines_with_name(candidate, "liquidEngine2-2")
            _ = candidate.mass
            if len(landing_engines) == 8 and not poodle_engines:
                stable_reads += 1
                if stable_reads >= 5:
                    return candidate
            else:
                stable_reads = 0
        except Exception as error:
            if error.__class__.__name__ != "ObjectNotLoadedException":
                raise
            stable_reads = 0
        time.sleep(0.1)
    raise RuntimeError("Не удалось устойчиво выбрать посадочный модуль.")


def reduce_separator_force(separator) -> None:
    """Снижает толчок разделителя Poodle до 20%, если поле доступно."""
    try:
        module = next(x for x in separator.part.modules if x.name == "ModuleDecouple")
        field = next(x for x in module.field_list if x.name == "ejectionForcePercent")
        field.float_value = POODLE_SEPARATION_FORCE_PERCENT
        print(f"Сила разделителя Poodle: {POODLE_SEPARATION_FORCE_PERCENT:.0f}%.")
    except (RuntimeError, StopIteration):
        print("Предупреждение: использую штатную силу разделителя Poodle.")


def wait_for_poodle_clearance(lander, poodle_stage, frame) -> None:
    """Ждёт, пока ступень Poodle удалится от посадочного аппарата на 5 м."""
    if poodle_stage is None:
        time.sleep(1.0)
        return

    deadline = time.monotonic() + POODLE_CLEARANCE_TIMEOUT
    last_distance = 0.0
    while time.monotonic() < deadline:
        try:
            separation = tuple(
                a - b
                for a, b in zip(lander.position(frame), poodle_stage.position(frame))
            )
            last_distance = _length(separation)
            if last_distance >= POODLE_CLEARANCE_DISTANCE:
                print(f"Расстояние до ступени Poodle: {last_distance:.1f} м.")
                return
        except RuntimeError:
            return
        time.sleep(0.1)
    raise RuntimeError(
        f"Poodle не отошёл на {POODLE_CLEARANCE_DISTANCE:.0f} м: "
        f"{last_distance:.1f} м."
    )


def find_poodle_stage(space_center, detached_vessel):
    """Находит отделённую ступень Poodle среди доступных объектов."""
    for candidate in (detached_vessel, *space_center.vessels):
        try:
            if engines_with_name(candidate, "liquidEngine2-2"):
                return candidate
        except RuntimeError:
            continue
    return None


def activate_landing_engines(vessel):
    engines = engines_with_name(vessel, "smallRadialEngine")
    if len(engines) != 8:
        raise RuntimeError(f"Посадочных двигателей: {len(engines)}, ожидалось 8.")
    for engine in engines:
        if not engine.has_fuel:
            raise RuntimeError("Посадочный двигатель не имеет доступного топлива.")
        if not engine.active:
            engine.active = True
    return engines


def deploy_landing_legs(vessel) -> None:
    legs = vessel.parts.legs
    if not legs:
        raise RuntimeError("Посадочные опоры не найдены.")
    for leg in legs:
        if leg.deployable and not leg.deployed:
            leg.deployed = True
    print(f"Посадочные опоры раскрыты: {len(legs)} шт.")


def validate_landing_vessel(conn, vessel):
    """Проверяет исходную орбиту, заряд и состав посадочной ступени."""
    if vessel is None:
        conn.close()
        raise RuntimeError("Активный корабль не найден.")

    orbit = vessel.orbit
    body = orbit.body
    error = None
    if body.name != "Mun":
        error = "Посадочный автопилот запускается только у Муны."
    elif orbit.eccentricity >= 1.0:
        error = "Сначала сформируйте связанную орбиту Муны."
    elif not (
        MIN_ORBIT_ALTITUDE <= orbit.periapsis_altitude
        and orbit.apoapsis_altitude <= MAX_ORBIT_ALTITUDE
    ):
        error = "Для посадки нужна связанная орбита высотой 15-120 км."

    if error is not None:
        conn.close()
        raise RuntimeError(error)

    charge, maximum = electric_charge(vessel)
    if charge < MIN_ELECTRIC_CHARGE:
        conn.close()
        raise RuntimeError("Недостаточно электричества для посадки.")
    engine_count = len(engines_with_name(vessel, "smallRadialEngine"))
    if engine_count != 8:
        conn.close()
        raise RuntimeError(
            f"Посадочных двигателей: {engine_count}, ожидалось 8."
        )
    return body, charge, maximum
