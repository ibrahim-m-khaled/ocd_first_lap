"""PLACEHOLDER wing map and ride-height setup for OCD's RIDE_HEIGHT aero model.

The real SF70H wing map will be measured in Assetto Corsa later. Until then:
    reference coefficients (A = 1 m^2): CzA = 2.20 front + 2.68 rear, CxA = 1.56
                                        (TUM laptime-simulation F1_Shanghai.ini)
    aero_level in [0, 1]   scales total CzA by 0.6..1.4 and CxA by 0.7..1.3   (PLACEHOLDER)
    aero_front_share       splits total CzA between front and rear lift       (PLACEHOLDER)
    ride-height sensitivity: each axle's CzA rises 2 % per cm below its map reference height
                                                                              (PLACEHOLDER)
OCD clamps each lift coefficient to [0, 5]; `lift_warnings` reports setups that reach it.
OCD's lift polynomials take its ride-height variable rh = dz - static_ride_height, where dz is the
axle's vertical body displacement (z up). Passing static_ride_height = -h_static therefore makes
rh the physical ride height h_static + dz, which is what the coefficients below assume.
"""
P = 'vehicle_dynamics_double_track.'
AERO = P + 'aerodynamics.'
CZA_FRONT_REF, CZA_REAR_REF, CXA_REF = 2.20, 2.68, 1.56
H_REF_FRONT_M, H_REF_REAR_M = 0.035, 0.085    # map reference heights (the default setup)
SENSITIVITY_PER_M = 2.0                       # 2 % CzA per cm below the reference height
CL_MAX = 5.0                                  # OCD's clamp in ride_height.cpp


def aero_coefficients(setup):
    """Return (CzA front, CzA rear, CxA) at the map reference heights."""
    total = (CZA_FRONT_REF + CZA_REAR_REF) * (0.6 + 0.8 * setup.aero_level)
    return (setup.aero_front_share * total, (1 - setup.aero_front_share) * total,
            CXA_REF * (0.7 + 0.6 * setup.aero_level))


def aero_parameters(setup, car):
    """OCD RIDE_HEIGHT aero parameters, plus the CoG height for the setup's ride heights.
    `car` is a translator.CarGeometry."""
    cza_f, cza_r, cxa = aero_coefficients(setup)
    h_f = setup.ride_height_front_m
    h_r = setup.ride_height_front_m + setup.rake_m
    l, l_f = car.wheelbase_m, car.cog_to_front_axle_m
    # Raising an axle raises the CoG by the same amount at that axle, interpolated to the CoG.
    dh_cog = ((h_f - H_REF_FRONT_M) * (l - l_f) + (h_r - H_REF_REAR_M) * l_f) / l
    zeros = {AERO + k: 0. for k in ('c2_F', 'c3_F', 'c1_R', 'c2_R', 'c3_R', 'c4', 'c5', 'c6',
                                    'a1_F', 'a2_F', 'a3_F', 'a2_R', 'a3_R', 'a4', 'a5', 'a6')}
    return {**zeros,
            AERO + 'A_m2': 1., AERO + 'c_d': cxa,
            AERO + 'l': l, AERO + 'l_f': l_f,
            AERO + 'static_ride_height_front_m': -h_f,
            AERO + 'static_ride_height_rear_m': -h_r,
            # c_l,front = CzA_F (1 + s (h_ref,F - rh_F)), likewise rear.
            AERO + 'c0': cza_f * (1 + SENSITIVITY_PER_M * H_REF_FRONT_M),
            AERO + 'c1_F': -cza_f * SENSITIVITY_PER_M,
            AERO + 'a0': cza_r * (1 + SENSITIVITY_PER_M * H_REF_REAR_M),
            AERO + 'a1_R': -cza_r * SENSITIVITY_PER_M,
            P + 'cog.height_m': car.cog_height_m + dh_cog}


def lift_warnings(setup):
    """Warn if a static lift coefficient (or one 2 cm lower) reaches OCD's clamp."""
    cza_f, cza_r, _ = aero_coefficients(setup)
    h_f = setup.ride_height_front_m
    h_r = h_f + setup.rake_m
    out = []
    for axle, cza, h_ref, h in (('front', cza_f, H_REF_FRONT_M, h_f), ('rear', cza_r, H_REF_REAR_M, h_r)):
        c_l = cza * (1 + SENSITIVITY_PER_M * (h_ref - (h - .02)))
        if c_l > CL_MAX:
            out.append(f'{axle} lift coefficient {c_l:.2f} reaches OCD clamp {CL_MAX} '
                       f'within 2 cm of static ride height')
    return out
