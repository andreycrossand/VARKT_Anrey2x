"""Проверки физики, численного метода и переноса закона управления."""
import ast
from dataclasses import replace
import math
import random
import unittest

import landing_model as model


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.initial, _, _ = model.load_experiment(model.REFERENCE)

    def test_coast_conserves_energy_and_angular_momentum(self):
        p = self.p
        radius = p.radius + 50000
        state = (radius, 0, 0, math.sqrt(p.mu/radius), 12000)
        energy = state[3]**2/2-p.mu/radius
        momentum = radius*state[3]
        for _ in range(1000):
            state = model.rk4_step(state, 1, p, 0)
        self.assertAlmostEqual(state[0], radius, delta=1e-5)
        self.assertAlmostEqual(state[0]*state[3]/momentum, 1, delta=1e-10)
        self.assertAlmostEqual((state[2]**2+state[3]**2)/2-p.mu/state[0], energy, delta=1e-6)
        self.assertEqual(state[4], 12000)

    def test_mass_consumption_matches_thrust_relation(self):
        state = self.initial
        gas = .6
        for _ in range(100):
            state = model.rk4_step(state, .01, self.p, gas)
        expected = self.initial[4]-gas*self.p.thrust/(self.p.isp*model.G0)
        self.assertAlmostEqual(state[4], expected, places=7)

    def test_rotation_makes_corotating_velocity_zero(self):
        r = 220000
        state = (r, 0, 0, self.p.omega*r, 12000)
        self.assertEqual(model.record(0, state, 0, self.p)['horizontal_speed_m_s'], 0)
        self.assertEqual(model.rhs(state, self.p, 0)[4], 0)

    def test_controller_matches_flown_source(self):
        # Только три чистые функции: снимок не импортируется и к KSP не подключается.
        tree = ast.parse((model.REFERENCE/'code/mun_landing_autopilot.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('clamp', 'target_descent_speed', 'descent_command')]
        settings = self.p.settings
        namespace = dict(DESCENT_SPEED_PROFILE=settings['descent_speed_profile'],
                         DESCENT_BURN_MARGIN=settings['descent_burn_margin'],
                         DESCENT_BURN_BUFFER=settings['descent_burn_buffer_m'],
                         TOUCHDOWN_HORIZONTAL_SPEED=settings['touchdown_horizontal_speed_m_s'])
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<flown_controller>', 'exec'), namespace)
        rng = random.Random(16)
        for _ in range(1000):
            h, vr, vh, mass = rng.uniform(0, 50000), rng.uniform(-500, 20), rng.uniform(0, 500), rng.uniform(8000, 14000)
            expected = namespace['descent_command'](h, vr, vh, mass, self.p.thrust, self.p.gravity)[0]
            if h < 25 and vr < -5:
                expected = 1.0
            self.assertAlmostEqual(model.gas_command(h, vr, vh, mass, self.p), expected)

    def test_input_step_rejected(self):
        with self.assertRaises(ValueError):
            model.simulate(self.p, self.initial, dt=0)


if __name__ == '__main__':
    unittest.main()
