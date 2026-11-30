BASE_FEATURES = ('right_ear','right_iris_x','right_iris_y','left_ear','left_iris_x',
                 'left_iris_y','pitch_deg','yaw_deg','roll_deg')
NEW_FEATURES = ('pitch_rate','yaw_rate','roll_rate','euler_rate_norm',
                'right_iris_vx','right_iris_vy','right_iris_speed',
                'left_iris_vx','left_iris_vy','left_iris_speed',
                'right_ear_rate','right_ear_abs_rate','right_ear_min',
                'left_ear_rate','left_ear_abs_rate','left_ear_min')
CHANNELS = (*BASE_FEATURES, *('valid_'+x for x in BASE_FEATURES), 'temporal_support',
            *NEW_FEATURES, *('valid_'+x for x in NEW_FEATURES))

THRESHOLD = 0.5
LABELS = {0: 'nonscripted', 1: 'scripted'}
