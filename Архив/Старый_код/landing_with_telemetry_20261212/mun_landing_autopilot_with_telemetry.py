from __future__ import annotations

import math
import time
# (75 с на разворот корабля, 3 с на запуск тяги Poodle, 2 с на сброс остаточной тяги перед расстыковкой, 1 с на проверку потери тяги у грунта);

import krpc

from landing_support_with_telemetry import (
    start_landing_telemetry, record_landing_telemetry, finish_landing_telemetry,
    wait_for_descent_window, update_coast_warp, stop_time_warp,
    MIN_ELECTRIC_CHARGE,#константа минимально допустимого заряда аккумуляторов; если заряд падает ниже этого порога, автопилот прерывает посадку
    activate_landing_engines, #  включает двигатели самого посадочного модуля после сброса ступени Poodle
    deploy_landing_legs, #  выпускает посадочные опоры (ноги) перед началом основного торможения
    electric_charge, #считывает текущий и максимальный запас электроэнергии (charge, maximum) на борту корабля.
    engines_with_name,#ищет на корабле все двигатели с заданным внутренним именем KSP
    find_landing_site, #  алгоритм поиска освещенной и достаточно ровной площадки на Муне; возвращает время начала маневра (site_ut), координаты (широту и долготу), угол Солнца и перепад высот рельефа.
    find_poodle_separator, # находит деталь-разделитель (декаплер), которая соединяет посадочный модуль со ступенью Poodle
    find_poodle_stage,# находит отделившуюся ступень Poodle как отдельный объект в космосе, чтобы отслеживать расстояние до нее
    reduce_separator_force,# уменьшает силу отстрела разделителя перед расстыковкой, чтобы отделившаяся ступень не толкнула и не закрутила легкий посадочный модуль
    validate_landing_vessel,# стартовая проверка корабля перед посадкой (проверяет, существует ли активный аппарат, находится ли он на орбите нужного небесного тела, есть ли у него необходимые узлы и ресурсы
    wait_for_lander,# ждет после команды decouple(), пока игра корректно переключит фокус и обновит структуру отделившегося посадочного модуля
    wait_for_poodle_clearance,#  контролирует, чтобы после короткого импульса отрыва посадочный модуль отошел от ступени Poodle на безопасное расстояние
)


MIN_LANDING_TWR = 1.25 # Запас тяги над лунным весом(при полном газу двиагтель дает на 25% больше силу чем сила тяжести)
POODLE_BRAKE_TARGET_SPEED = 5.0 # Цель предварительного торможения Poodle(Желаемая скорость для начала посадки после схода с орбиты)
TOUCHDOWN_HORIZONTAL_SPEED = 2.0 # Предел боковй скорости касания( скорость при посадке на грунт не должна первышать этого значения, иначе аппарат завалиться на бок)
TOUCHDOWN_ALTITUDE = 4.0 # Высота программного критерия касания (на этой высоте от грунта посадка считается успешной и отключается двигатель(отсчет высоты от центра масс))
TOUCHDOWN_SPEED = 1.5 # Предел вертикальносй скрости касания (скорость с которой аппарат касается грунта(амортизаторы легко гасят))
ALIGNMENT_TIMEOUT = 75.0 #лимит времени (с) на разворот корабля в ретроград
DESCENT_BURN_MARGIN = 1.12 # 12% запаса к идеальному тормозному пути
DESCENT_BURN_BUFFER = 100.0 # Фиксированный запас высоты прибавляется к идеальному тормозному пути чтоб аппарат достиг нужной скорости за 100 метров до касания грунта)
DESCENT_SPEED_PROFILE = ( # Таблица ограничения скорости снижения в зависимости от высоты)
    (15_000.0, -85.0),
    (8_000.0, -65.0),
    (4_000.0, -45.0),
    (2_000.0, -30.0),
    (800.0, -18.0),
    (300.0, -10.0),
    (100.0, -6.0),
    (30.0, -3.0),
)


def clamp(value: float, lower: float, upper: float) -> float: # Ограничивает число диапазоном
    return max(lower, min(upper, value))


def vector_subtract(left, right):# разность векторов
    return tuple(a - b for a, b in zip(left, right))


def vector_scale(vector, factor: float):# Умножение вектора на скаляр
    return tuple(component * factor for component in vector)


def vector_dot(left, right) -> float:# Скалярное произведение 2 векторов(проекция)
    return sum(a * b for a, b in zip(left, right))


def vector_length(vector) -> float:# длина вектора
    return math.sqrt(vector_dot(vector, vector))


def normalized(vector):# Единичный вектор того же направления
    length = vector_length(vector)
    if length <= 0.0:
        raise RuntimeError("Не удалось определить направление в пространстве")
    return tuple(component / length for component in vector)


def point_opposite_velocity(vessel, autopilot, frame) -> tuple[float, float]:# разворачивает вектор скорости так чтоб погасить и вертикальную скорость до минимума и горизонтальную
    position = vessel.position(frame)
    velocity = vessel.velocity(frame)
    up = normalized(position)
    vertical_speed = vector_dot(velocity, up)
    horizontal = vector_subtract(velocity, vector_scale(up, vertical_speed))
    horizontal_speed = vector_length(horizontal)
    if vector_length(velocity) <= 0.1:
        direction = up
    else:
        direction = normalized(vector_scale(velocity, -1.0))
    autopilot.target_direction = direction
    return vertical_speed, horizontal_speed


def wait_for_alignment(vessel, autopilot) -> None:  # Функция проверки полного разворота на орбите перед включением двигателей для оттормаживания с погрешностью 5 градусов
    deadline = time.monotonic() + ALIGNMENT_TIMEOUT
    while time.monotonic() < deadline:
        charge, _ = electric_charge(vessel)
        if charge < MIN_ELECTRIC_CHARGE:
            raise RuntimeError("Недостаточно электричества для наведения")
        if autopilot.error <= 5.0:
            return
        time.sleep(0.1)
    raise RuntimeError(
        f"Аппарат не развернулся к торможению за {ALIGNMENT_TIMEOUT:.0f} с."
    )


def align_retrograde(vessel, frame, use_rcs: bool = False):# Делает разворот аппарата до совпадения с заданным векотром
    control = vessel.control
    autopilot = vessel.auto_pilot
    control.sas = False
    control.rcs = use_rcs and bool(vessel.parts.rcs)
    autopilot.reference_frame = frame
    point_opposite_velocity(vessel, autopilot, frame)
    autopilot.engaged = True
    wait_for_alignment(vessel, autopilot)
    return autopilot


def brake_with_poodle(vessel, autopilot, frame) -> None:# Выжимает псоледнее из модуля который нужно будет отстегнуть
    engines = engines_with_name(vessel, "liquidEngine2-2")
    if len(engines) != 1:
        raise RuntimeError(f"Ожидался один Poodle, найдено: {len(engines)}.")
    engine = engines[0]
    if not engine.has_fuel:
        print("Ступень Poodle пуста; отделяю её без дополнительного импульса.")
        return
    if not engine.active: # Активация ступени
        engine.active = True

    control = vessel.control
    control.throttle = 0.0
    autopilot.reference_frame = frame
    point_opposite_velocity(vessel, autopilot, frame)
    autopilot.engaged = True
    wait_for_alignment(vessel, autopilot)
    print("Использую остаток топлива Poodle для начального торможения.")
    control.throttle = 1.0
    thrust_deadline = time.monotonic() + 3.0

    while engine.has_fuel:
        vertical_speed, horizontal_speed = point_opposite_velocity(
            vessel, autopilot, frame
        )
        total_speed = math.hypot(vertical_speed, horizontal_speed)
        if total_speed <= POODLE_BRAKE_TARGET_SPEED:
            break
        if vessel.thrust < 1.0 and time.monotonic() >= thrust_deadline:
            control.throttle = 0.0
            raise RuntimeError("Poodle не создал тягу перед посадкой.")
        altitude = vessel.flight(vessel.orbit.body.reference_frame).surface_altitude
        if altitude < 8_000.0:
            print("Высота ниже 8 км; передаём торможение посадочной ступени.")
            break
        time.sleep(0.05)

    control.throttle = 0.0
    engine.active = False
    vertical_speed, horizontal_speed = point_opposite_velocity(vessel, autopilot, frame)
    print(f"Poodle выключен: Vгор={horizontal_speed:.1f}, "
          f"Vверт={vertical_speed:.1f} м/с.")


def safely_separate_poodle(space_center, vessel, separator):#Отклюяение пудла и отскок от него чтоб не удариться
    control = vessel.control
    control.throttle = 0.0
    control.rcs = False

    frame = vessel.orbit.body.reference_frame
    align_retrograde(vessel, frame)

    quiet_samples = 0
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and quiet_samples < 2:
        if vessel.thrust < 1.0:
            quiet_samples += 1
        else:
            quiet_samples = 0
        time.sleep(0.1)
    if quiet_samples < 2:
        raise RuntimeError("Poodle не успел полностью погасить тягу перед отделением.")

    reduce_separator_force(separator)# Уменьшает силу оттолчка разделителя для аккуратного разделения
    detached_vessel = separator.decouple()
    vessel = wait_for_lander(space_center)
    control = vessel.control
    control.throttle = 0.0
    control.sas = False

    if engines_with_name(vessel, "liquidEngine2-2"):
        raise RuntimeError("Poodle всё ещё принадлежит посадочному модулю.")

    align_retrograde(vessel, frame, use_rcs=True)
    poodle_stage = find_poodle_stage(space_center, detached_vessel)
    activate_landing_engines(vessel)
    control.throttle = 0.15
    time.sleep(0.60)
    control.throttle = 0.0
    wait_for_poodle_clearance(vessel, poodle_stage, frame)
    control.rcs = False
    print("Отделение Poodle подтверждено; ступени безопасно разошлись.")
    return vessel


def target_descent_speed(radar_altitude: float) -> float: # Возвращает нужную скорость при конкретной высоте при помощи таблицы DESCENT_SPEED_PROFILE
    """Возвращает целевую вертикальную скорость для текущей радиовысоты."""
    for altitude, speed in DESCENT_SPEED_PROFILE:
        if radar_altitude > altitude:
            return speed
    return -0.8


def emergency_stop() -> None:# При аварийных ситуациях отрубает движки врубает стабилизатор и ждет ручного управления
    try:
        conn = krpc.connect(name="Luna-16 landing emergency stop")
        vessel = conn.space_center.active_vessel
        stop_time_warp(conn.space_center)
        if vessel is not None:
            vessel.control.throttle = 0.0
            vessel.auto_pilot.engaged = False
            vessel.control.sas = True
        conn.close()
    except Exception:
        pass


def run() -> None: # Весь путь с использованием предыдущих функций
    conn = krpc.connect(name="Luna-16 Mun landing autopilot")# Провкрка соединения и диагностика коробля по данным места(Луна), батарея текущая и максимальная ее емкость
    space_center = conn.space_center
    vessel = space_center.active_vessel
    body, charge, maximum = validate_landing_vessel(conn, vessel)

    site_ut, latitude, longitude, illumination, variation = find_landing_site(conn, vessel) # Нахождение места для посадки(вывод: время начала посадки, долгота и широта площадки, угол наклона солнца и перепад рельефа
    print(f"Корабль: {vessel.name}")
    orbit = vessel.orbit
    print(f"Орбита Муны: Pe={orbit.periapsis_altitude / 1000:.1f} км, "
        f"Ap={orbit.apoapsis_altitude / 1000:.1f} км.")
    print(f"Аккумулятор: {charge:.1f}/{maximum:.1f} EC.")
    print(f"Участок: {latitude:.2f}°, {longitude:.2f}°; "
        f"Солнце {illumination:.1f}°, перепад {variation:.0f} м.")
    print(f"До начала посадки: {(site_ut - space_center.ut) / 60.0:.1f} мин.")

    if input("Для начала посадки введите ПОСАДКА: ").strip().upper() != "ПОСАДКА":
        conn.close()
        print("Посадка отменена.")
        return

    if space_center.can_save:
        space_center.quicksave()
        print("Создано быстрое сохранение перед посадкой.")

    wait_for_descent_window(space_center, vessel, site_ut)

    control = vessel.control
    control.throttle = 0.0
    frame = body.reference_frame
    autopilot = vessel.auto_pilot
    brake_with_poodle(vessel, autopilot, frame)

    separator = find_poodle_separator(vessel)
    vessel = safely_separate_poodle(space_center, vessel, separator)
    control = vessel.control
    autopilot = vessel.auto_pilot

    engines = activate_landing_engines(vessel)
    deploy_landing_legs(vessel)
    max_thrust = sum(engine.max_vacuum_thrust for engine in engines) #Суммирует тягу всех запущенных двигателей
    local_gravity = body.surface_gravity
    twr = max_thrust / max(vessel.mass * local_gravity, 1.0)
    print(f"Посадочная ступень: {vessel.mass / 1000:.2f} т, TWR {twr:.2f}.")
    if twr < MIN_LANDING_TWR:
        raise RuntimeError(f"Недостаточная тяговооружённость для посадки: {twr:.2f}.")

    autopilot = align_retrograde(vessel, frame, use_rcs=True)
    control.rcs = False
    start_landing_telemetry(space_center, vessel, engines, globals())
    print("Начинаю совмещённое ретроградное торможение.")
    previous_report_altitude = float("inf")
    zero_thrust_since = None # Обнуление таймера для проверки того что при включенном газе чтото происходит
    while True:
        vertical_speed, horizontal_speed = point_opposite_velocity(vessel, autopilot, frame)
        flight = vessel.flight(body.reference_frame)
        radar_altitude = max(0.0, flight.surface_altitude)

        target_speed = target_descent_speed(radar_altitude)
        downward_speed = max(0.0, -vertical_speed)
        target_downward_speed = max(0.0, -target_speed)
        maximum_acceleration = vessel.available_thrust / max(vessel.mass, 1.0)
        braking_acceleration = max(0.1, maximum_acceleration - local_gravity)
        speed_to_remove_squared = max(0.0, downward_speed**2 + horizontal_speed**2 - target_downward_speed**2)
        stopping_distance = speed_to_remove_squared / (2.0 * braking_acceleration)
        ignition_altitude = (stopping_distance * DESCENT_BURN_MARGIN + DESCENT_BURN_BUFFER)

        if update_coast_warp(space_center, vessel, radar_altitude, vertical_speed, ignition_altitude):
            time.sleep(0.05)
            continue

        if radar_altitude > ignition_altitude and radar_altitude > 300.0:
            control.throttle = 0.0
        elif vertical_speed < target_speed - 2.0 or horizontal_speed > TOUCHDOWN_HORIZONTAL_SPEED:
            control.throttle = 1.0
        else:
            speed_error = target_speed - vertical_speed
            desired_acceleration = local_gravity + speed_error
            hover_throttle = vessel.mass * max(0.0, desired_acceleration) / max(vessel.available_thrust, 1.0)
            control.throttle = clamp(hover_throttle, 0.0, 1.0)

        if control.throttle > 0.05 and vessel.thrust < 1.0:
            if zero_thrust_since is None:
                zero_thrust_since = time.monotonic()
            elif time.monotonic() - zero_thrust_since >= 1.0:# При отсутствии тяги более 1 секунды
                control.throttle = 0.0
                if not any(engine.has_fuel for engine in engines):
                    raise RuntimeError("Посадочные двигатели выработали топливо.")
                raise RuntimeError("Посадочные двигатели потеряли тягу.")
        else:
            zero_thrust_since = None

        charge, _ = electric_charge(vessel)
        if charge < MIN_ELECTRIC_CHARGE:
            control.throttle = 0.0
            raise RuntimeError("Заряд стал критическим во время посадки.")
        if radar_altitude < previous_report_altitude - 1_000.0: #Каждые 1000 метров высоты печатает сводку
            print(f"H={radar_altitude / 1000:.1f} км; "
                f"Vверт={vertical_speed:.1f}, Vгор={horizontal_speed:.1f} м/с; "
                f"путь={stopping_distance / 1000:.1f} км.")
            previous_report_altitude = radar_altitude

        landed = vessel.situation == space_center.VesselSituation.landed # Проверка присвоения статуса приземления
        if landed or radar_altitude <= TOUCHDOWN_ALTITUDE and abs(vertical_speed) <= TOUCHDOWN_SPEED and horizontal_speed <= TOUCHDOWN_HORIZONTAL_SPEED:
            break
        if radar_altitude < 25.0 and vertical_speed < -5.0:
            control.throttle = 1.0
        record_landing_telemetry(control.throttle, radar_altitude, vertical_speed, horizontal_speed, ignition_altitude)
        time.sleep(0.05)

    control.throttle = 0.0
    autopilot.engaged = False
    control.sas = True
    finish_landing_telemetry()
    time.sleep(2.0)
    flight = vessel.flight(body.reference_frame)
    print(f"Посадка: {flight.latitude:.3f}°, {flight.longitude:.3f}°.")
    liquid_fuel = vessel.resources.amount("LiquidFuel")
    oxidizer = vessel.resources.amount("Oxidizer")
    print(f"Топливо: LF={liquid_fuel:.1f}, Ox={oxidizer:.1f}.")
    conn.close()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt as error:
        emergency_stop()
        finish_landing_telemetry(error)
        print("\nПосадка остановлена пользователем.")
    except Exception as error:
        emergency_stop()
        finish_landing_telemetry(error)
        print(f"\nАВАРИЙНАЯ ОСТАНОВКА: {error}")
        raise
