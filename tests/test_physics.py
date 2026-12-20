import unittest
import numpy as np
import pandas as pd

import data_processor as dp


class TestPhysicsEngine(unittest.TestCase):
    def test_earth_reference_values(self):
        earth = pd.DataFrame([{
            "pl_name": "Earth",
            "pl_orbper": 365.25,
            "pl_orbsmax": 1.0,
            "pl_rade": 1.0,
            "pl_masse": 1.0,
            "pl_dens": 5.51,
            "pl_orbeccen": 0.0167,
            "pl_insol": 1.0,
            "pl_eqt": 255.0,
            "st_teff": 5778.0,
            "st_rad": 1.0,
            "st_mass": 1.0,
            "st_lum": 1.0,
        }])
        out = dp.apply_physics_engine(earth).iloc[0]
        self.assertAlmostEqual(out["density_ratio"], 1.0, places=3)
        self.assertAlmostEqual(out["escape_vel"], 1.0, places=3)
        self.assertAlmostEqual(out["temp_diff_norm"], (5778.0 - 255.0) / 5778.0, places=5)
        self.assertEqual(out["is_imputed_pl_eqt"], 0)

    def test_missing_fields_flagged_not_earth_defaulted(self):
        sparse = pd.DataFrame([{"pl_name": "Sparse-1", "pl_orbeccen": np.nan}])
        out = dp.apply_physics_engine(sparse).iloc[0]
        self.assertEqual(out["is_imputed_pl_eqt"], 1)
        self.assertEqual(out["is_imputed_pl_insol"], 1)
        self.assertTrue(pd.isna(out["pl_eqt"]))

    def test_no_division_by_zero_edge_cases(self):
        zero_star = pd.DataFrame([{
            "pl_name": "ZeroEdge",
            "pl_rade": 0.0,
            "pl_masse": 1.0,
            "st_mass": 0.0,
            "pl_orbper": 0.0,
            "pl_eqt": 255.0,
            "pl_orbeccen": 0.0,
        }])
        out = dp.apply_physics_engine(zero_star).iloc[0]
        self.assertFalse(np.isinf(out["escape_vel"]))
        self.assertFalse(np.isinf(out["mass_ratio"]))


if __name__ == "__main__":
    unittest.main()
