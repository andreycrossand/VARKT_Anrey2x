"""Плоская модель посадки: пять ОДУ, RK4, сравнение с опорной телеметрией.

Запуск из корня проекта:
    .venv/bin/python analysis/landing_model.py
Для расчёта нужны только стандартные библиотеки Python. Если установлен
matplotlib, дополнительно сохраняется график. kRPC и запущенный KSP не нужны.

Модель: центральная гравитация, переменная масса, мгновенное ретроградное
наведение, газ с дискретным обновлением. Вращением Муны пренебрегаем:
наведение и выбор газа используют инерциальные скорости, как в документе
«Физическая_и_математическая_модель_Луна-16_упрощённая.docx».
Рабочий посадочный автопилот по-прежнему использует скорость поверхности.
Для сравнения из телеметрии берутся именно инерциальные скорости.
Поверхность — сфера на высоте местности в точке фактического касания.
Высота местности и расстояние центра аппарата до поверхности при контакте
берутся из измерений как геометрические параметры, а не подгоняются по времени.
Это воспроизведение данного эксперимента, не независимая верификация модели.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'telemetry/reference_landing_20261208_012101'
G0 = 9.80665
State = tuple[float, float, float, float, float]  # r, phi, vr, vphi, m


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def length(v):
    return math.sqrt(dot(v, v))


def vector(row, prefix):
    return tuple(float(row[f'{prefix}_{axis}']) for axis in 'xyz')


@dataclass(frozen=True)
class Parameters:
    mu: float
    radius: float
    gravity: float
    thrust: float
    isp: float
    dry_mass: float
    terrain_elevation: float
    contact_clearance: float
    settings: dict


def load_experiment(directory: Path):
    """Начальное состояние и параметры читаются из выбранной опорной посадки."""
    manifest_path = directory / 'experiment.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for name in ('conditions.json', 'flight.csv'):
            expected = manifest['files'][name]['sha256']
            actual = hashlib.sha256((directory/name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Контрольная сумма опорного файла изменилась: {name}')
    data = json.loads((directory/'conditions.json').read_text(encoding='utf-8'))
    with (directory/'flight.csv').open(encoding='utf-8', newline='') as file:
        measurements = list(csv.DictReader(file))
    initial = data['initial']
    contact = next(e for e in data['events'] if e['event'] == 'touchdown')
    position = vector(initial, 'position_inertial_m')
    velocity = vector(initial, 'velocity_inertial_m_s')
    radius = length(position)
    up = tuple(x/radius for x in position)
    vr = dot(velocity, up)
    tangent = tuple(v-vr*u for v, u in zip(velocity, up))
    vt = length(tangent)
    if vt < 1e-9:
        raise ValueError('Начальная орбитальная плоскость не определена.')
    engines = data['engines']
    thrust = sum(e['max_vacuum_thrust_n'] for e in engines)
    # Эффективный Isp выводится из суммарного расхода, а не среднего арифметического.
    isp = thrust / sum(e['max_vacuum_thrust_n']/e['vacuum_specific_impulse_s'] for e in engines)
    params = Parameters(data['mu_m3_s2'], data['radius_m'],
                        data['surface_gravity_m_s2'], thrust, isp,
                        data['dry_mass_kg'],
                        contact['mean_altitude_m']-contact['surface_altitude_m'],
                        contact['surface_altitude_m'], data['settings'])
    state = (radius, 0.0, vr, vt, initial['mass_kg'])
    return params, state, data, measurements


def gas_command(height, vr, vh, mass, p: Parameters):
    """Логика газа из полётного кода; vh здесь инерциальная скорость |vphi|."""
    target = next((speed for boundary, speed in p.settings['descent_speed_profile']
                   if height > boundary), -0.8)
    acceleration = max(0.1, p.thrust/max(mass, 1.0)-p.gravity)
    distance = max(0.0, max(0.0, -vr)**2+vh**2-max(0.0, -target)**2)/(2*acceleration)
    ignition = distance*p.settings['descent_burn_margin']+p.settings['descent_burn_buffer_m']
    if height > ignition and height > 300:
        gas = 0.0
    elif vr < target-2 or vh > p.settings['touchdown_horizontal_speed_m_s']:
        gas = 1.0
    else:
        gas = max(0.0, min(1.0, mass*max(0.0, p.gravity+target-vr)/max(p.thrust, 1.0)))
    if height < 25 and vr < -5:
        gas = 1.0
    return gas


def rhs(y: State, p: Parameters, gas: float) -> State:
    """Правые части пяти уравнений; газ постоянен между командами регулятора.

    Вращение Муны не учитывается. Тяга противоположна инерциальной скорости:
    cos(alpha)=-vr/V; sin(alpha)=-vphi/V, V=hypot(vr, vphi).
    """
    r, phi, vr, vt, mass = y
    speed = math.hypot(vr, vt)
    cos_alpha, sin_alpha = ((-vr/speed, -vt/speed)
                            if speed > 0.1 else (1.0, 0.0))
    thrust = gas*p.thrust
    return (vr, vt/r,
            vt*vt/r-p.mu/(r*r)+thrust/mass*cos_alpha,
            -vr*vt/r+thrust/mass*sin_alpha,
            -thrust/(p.isp*G0))


def rk4_step(y: State, dt: float, p: Parameters, gas: float) -> State:
    """Классический метод Рунге — Кутты четвёртого порядка."""
    def shifted(k, fraction):
        return tuple(v+dt*fraction*s for v, s in zip(y, k))
    k1 = rhs(y, p, gas)
    k2 = rhs(shifted(k1, 0.5), p, gas)
    k3 = rhs(shifted(k2, 0.5), p, gas)
    k4 = rhs(shifted(k3, 1.0), p, gas)
    return tuple(v+dt*(a+2*b+2*c+d)/6 for v, a, b, c, d in zip(y, k1, k2, k3, k4))


def simulate(p: Parameters, initial: State, dt=0.01, control_period=0.05, limit=1200.0):
    """Решает задачу Коши до касания; затем поверхность не интегрируется.

    Конец управления на высоте до 4 м и физическое касание разделены:
    после отключения двигателей продолжается баллистическое движение.
    Ориентирование всё ещё идеальное. Столкновение определяется геометрией.
    """
    if dt <= 0 or control_period <= 0 or limit <= 0:
        raise ValueError('Шаг, период управления и время расчёта должны быть положительными.')
    surface = p.radius+p.terrain_elevation
    contact_radius = surface+p.contact_clearance
    t, y = 0.0, initial
    output = []
    stopped = None
    control_index = 0
    gas = 0.0
    next_control = 0.0
    while t < limit:
        height = y[0]-surface
        vh = abs(y[3])
        if t >= next_control-1e-10:
            if stopped is None:
                if (height <= p.settings['touchdown_altitude_m']
                    and abs(y[2]) <= p.settings['touchdown_vertical_speed_m_s']
                    and vh <= p.settings['touchdown_horizontal_speed_m_s']):
                    stopped = t
                gas = 0.0 if stopped is not None else gas_command(height, y[2], vh, y[4], p)
            control_index += 1
            next_control = control_index*control_period
        output.append(record(t, y, gas, p))
        step = min(dt, next_control-t, limit-t)
        if gas > 0:
            remaining = y[4]-p.dry_mass
            if remaining <= 1e-8:
                raise RuntimeError('Модель израсходовала доступное топливо до касания.')
            step = min(step, remaining*p.isp*G0/(gas*p.thrust))
        new = rk4_step(y, step, p, gas)
        if y[0] > contact_radius >= new[0] and new[2] < 0:
            # Уточнение события касания бисекцией внутри последнего шага RK4.
            lo, hi = 0.0, step
            for _ in range(35):
                middle = (lo+hi)/2
                if rk4_step(y, middle, p, gas)[0] > contact_radius:
                    lo = middle
                else:
                    hi = middle
            output.append(record(t+hi, rk4_step(y, hi, p, gas), gas, p))
            return output, stopped
        y, t = new, t+step
    raise RuntimeError(f'Касание не достигнуто за {limit:g} с; результат не выдаётся за посадку.')


def record(t, y, gas, p):
    r, phi, vr, vt, mass = y
    return dict(t_s=t, r_m=r, phi_rad=phi, altitude_m=r-p.radius,
                radar_altitude_m=r-p.radius-p.terrain_elevation,
                vertical_speed_m_s=vr, horizontal_speed_m_s=abs(vt),
                inertial_tangential_speed_m_s=vt, mass_kg=mass, throttle=gas)


def measured_series(rows):
    """Инерциальные компоненты телеметрии для сравнения с невращающейся моделью.

    Сам полёт KSP не меняется: его автопилот управляет по скорости поверхности.
    Подмена инерциальной скорости поверхностной исказила бы график расхождений.
    """
    result = []
    for row in rows:
        position = vector(row, 'position_inertial_m')
        velocity = vector(row, 'velocity_inertial_m_s')
        vr = dot(position, velocity)/length(position)
        vh = length(tuple(v-vr*x/length(position) for v, x in zip(velocity, position)))
        item = dict(t_s=float(row['t_s']), altitude_m=float(row['mean_altitude_m']),
                    vertical_speed_m_s=vr, horizontal_speed_m_s=vh,
                    mass_kg=float(row['mass_kg']))
        # Событийные записи иногда имеют одну временную отметку: оставляем последнюю.
        if result and item['t_s'] == result[-1]['t_s']:
            result[-1] = item
        else:
            result.append(item)
    if any(b['t_s'] <= a['t_s'] for a, b in zip(result, result[1:])):
        raise ValueError('Временные отметки телеметрии не возрастают.')
    return result


def interpolate(rows, times, t, key):
    """Линейная интерполяция без экстраполяции за пределы данных."""
    if t < times[0]-1e-8 or t > times[-1]+1e-8:
        raise ValueError('Запрошена экстраполяция за пределы сравниваемого участка.')
    j = min(max(1, bisect.bisect_left(times, t)), len(times)-1)
    a, b = rows[j-1], rows[j]
    q = (t-a['t_s'])/(b['t_s']-a['t_s'])
    return a[key]+q*(b[key]-a[key])


def compare(model, actual, observed_touchdown, spacing=0.25):
    """Ошибки на равномерной сетке только до более раннего касания."""
    end = min(model[-1]['t_s'], observed_touchdown)
    mt, at = [r['t_s'] for r in model], [r['t_s'] for r in actual]
    keys = ('altitude_m', 'vertical_speed_m_s', 'horizontal_speed_m_s', 'mass_kg')
    paired = []
    for index in range(math.floor(end/spacing)+1):
        t = index*spacing
        row = dict(t_s=t)
        for key in keys:
            row['model_'+key] = interpolate(model, mt, t, key)
            row['ksp_'+key] = interpolate(actual, at, t, key)
            row['error_'+key] = row['model_'+key]-row['ksp_'+key]
        paired.append(row)
    errors = {}
    for key in keys:
        values = [r['error_'+key] for r in paired]
        errors[key] = dict(rmse=math.sqrt(sum(v*v for v in values)/len(values)),
                           max_abs=max(abs(v) for v in values))
    return paired, errors


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(paired, output):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    names = [('altitude_m', 'Высота над средним радиусом, м'),
             ('vertical_speed_m_s', 'Вертикальная скорость, м/с'),
             ('horizontal_speed_m_s', 'Инерциальная касательная скорость по модулю, м/с'),
             ('mass_kg', 'Масса, кг')]
    for ax, (key, title) in zip(axes.flat, names):
        ax.plot([r['t_s'] for r in paired], [r['ksp_'+key] for r in paired], label='KSP', lw=2)
        ax.plot([r['t_s'] for r in paired], [r['model_'+key] for r in paired], label='Модель (2D)', ls='--')
        ax.set(title=title, xlabel='Игровое время от контрольной точки, с')
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle('Luna-16: модель без вращения Муны и телеметрия KSP\nСкорости в инерциальной системе; общий участок до более раннего касания')
    fig.savefig(output/'comparison.png', dpi=160)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=ROOT/'analysis/results/reference_landing_no_rotation')
    parser.add_argument('--dt', type=float, default=0.01)
    parser.add_argument('--control-period', type=float, default=0.05)
    args = parser.parse_args()
    p, initial, metadata, rows = load_experiment(args.data)
    print('Решаю пять ОДУ без вращения Муны; KSP и kRPC не используются.', flush=True)
    model, stopped = simulate(p, initial, args.dt, args.control_period)
    finer, _ = simulate(p, initial, args.dt/2, args.control_period)
    contact = next(e for e in metadata['events'] if e['event'] == 'touchdown')
    paired, errors = compare(model, measured_series(rows), contact['t_s'])
    used_model = initial[4]-model[-1]['mass_kg']
    used_ksp = initial[4]-contact['mass_kg']
    summary = dict(source=str(args.data.resolve()),
                   model='planar five-state inertial polar ODE; no body rotation; flat terrain',
                   comparison_velocity_frame='body.non_rotating_reference_frame',
                   flight_guidance_velocity_frame='body.reference_frame (unchanged autopilot)',
                   integrator='RK4; held throttle between control updates', dt_s=args.dt,
                   control_period_s=args.control_period,
                   parameters=vars(p), initial_state=dict(zip(('r_m','phi_rad','vr_m_s','vphi_m_s','mass_kg'), initial)),
                   model_touchdown_s=model[-1]['t_s'], ksp_touchdown_s=contact['t_s'],
                   touchdown_error_s=model[-1]['t_s']-contact['t_s'],
                   model_control_stopped_s=stopped,
                   model_propellant_used_kg=used_model, ksp_propellant_used_kg=used_ksp,
                   propellant_error_kg=used_model-used_ksp,
                   finer_dt_s=args.dt/2, finer_touchdown_s=finer[-1]['t_s'],
                   step_halving_touchdown_difference_s=finer[-1]['t_s']-model[-1]['t_s'],
                   comparison_spacing_s=0.25, comparison_end_s=paired[-1]['t_s'], errors=errors,
                   assumptions=[
                       'Тяга модели мгновенно ориентирована против инерциальной скорости; динамика поворота отсутствует.',
                       'Движение плоское; вращение Муны полностью отброшено.',
                       'Полётный автопилот не изменён и ориентируется по скорости поверхности вращающейся Муны.',
                       'Скорости модели и KSP на графиках взяты в одной невращающейся системе.',
                       'Контроллер обновляется через фиксированные игровые интервалы, а в KSP — с переменными задержками RPC.',
                       'Поверхность сферическая на измеренной высоте точки касания, реальный рельеф вдоль пути не моделируется.',
                       'Расстояние центра до поверхности при контакте взято из записи касания.',
                       'Все двигатели имеют постоянную вакуумную тягу и Isp; начальная масса включает всё топливо.',
                       'Ускорение времени KSP не применяется к физическому времени расчёта.',
                       'Тот же эксперимент использован для задания геометрии: это воспроизведение, не независимая проверка.'])
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'model.csv', model)
    write_csv(args.output/'comparison.csv', paired)
    (args.output/'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    plotted = plot_results(paired, args.output)
    print(f"Касание: модель {model[-1]['t_s']:.3f} с; KSP {contact['t_s']:.3f} с.")
    print(f"Расхождение времени: {summary['touchdown_error_s']:+.3f} с.")
    print(f"Уменьшение шага вдвое меняет время на {summary['step_halving_touchdown_difference_s']:+.4f} с.")
    print(f'Результаты: {args.output.resolve()}')
    if not plotted:
        print('График пропущен: matplotlib не установлен. CSV и JSON сохранены.')


if __name__ == '__main__':
    main()
