from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class G1_29DOFRoughCfg(LeggedRobotCfg):

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.8]

        default_joint_angles = {
            # Left leg
            'left_hip_pitch_joint': -0.1,
            'left_hip_roll_joint': 0.0,
            'left_hip_yaw_joint': 0.0,
            'left_knee_joint': 0.3,
            'left_ankle_pitch_joint': -0.2,
            'left_ankle_roll_joint': 0.0,

            # Right leg
            'right_hip_pitch_joint': -0.1,
            'right_hip_roll_joint': 0.0,
            'right_hip_yaw_joint': 0.0,
            'right_knee_joint': 0.3,
            'right_ankle_pitch_joint': -0.2,
            'right_ankle_roll_joint': 0.0,

            # Waist
            'waist_yaw_joint': 0.0,
            'waist_roll_joint': 0.0,
            'waist_pitch_joint': 0.0,

            # Left arm
            'left_shoulder_pitch_joint': 0.3,
            'left_shoulder_roll_joint': 0.25,
            'left_shoulder_yaw_joint': 0.0,
            'left_elbow_joint': 0.97,
            'left_wrist_roll_joint': 0.15,
            'left_wrist_pitch_joint': 0.0,
            'left_wrist_yaw_joint': 0.0,

            # Right arm
            'right_shoulder_pitch_joint': 0.3,
            'right_shoulder_roll_joint': -0.25,
            'right_shoulder_yaw_joint': 0.0,
            'right_elbow_joint': 0.97,
            'right_wrist_roll_joint': -0.15,
            'right_wrist_pitch_joint': 0.0,
            'right_wrist_yaw_joint': 0.0,
        }

    class env(LeggedRobotCfg.env):
        num_envs = 64
        num_observations = 98
        num_privileged_obs = 101
        num_actions = 29

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = False

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        action_scale = 0.25
        decimation = 4

        stiffness = {
            # Legs
            'left_hip_pitch_joint': 100.0,
            'left_hip_roll_joint': 100.0,
            'left_hip_yaw_joint': 100.0,
            'left_knee_joint': 150.0,
            'left_ankle_pitch_joint': 40.0,
            'left_ankle_roll_joint': 40.0,

            'right_hip_pitch_joint': 100.0,
            'right_hip_roll_joint': 100.0,
            'right_hip_yaw_joint': 100.0,
            'right_knee_joint': 150.0,
            'right_ankle_pitch_joint': 40.0,
            'right_ankle_roll_joint': 40.0,

            # Waist
            'waist_yaw_joint': 200.0,
            'waist_roll_joint': 200.0,
            'waist_pitch_joint': 200.0,

            # Arms
            'left_shoulder_pitch_joint': 40.0,
            'left_shoulder_roll_joint': 40.0,
            'left_shoulder_yaw_joint': 40.0,
            'left_elbow_joint': 40.0,
            'left_wrist_roll_joint': 40.0,
            'left_wrist_pitch_joint': 40.0,
            'left_wrist_yaw_joint': 40.0,

            'right_shoulder_pitch_joint': 40.0,
            'right_shoulder_roll_joint': 40.0,
            'right_shoulder_yaw_joint': 40.0,
            'right_elbow_joint': 40.0,
            'right_wrist_roll_joint': 40.0,
            'right_wrist_pitch_joint': 40.0,
            'right_wrist_yaw_joint': 40.0,
        }

        damping = {
            # Legs
            'left_hip_pitch_joint': 2.0,
            'left_hip_roll_joint': 2.0,
            'left_hip_yaw_joint': 2.0,
            'left_knee_joint': 4.0,
            'left_ankle_pitch_joint': 2.0,
            'left_ankle_roll_joint': 2.0,

            'right_hip_pitch_joint': 2.0,
            'right_hip_roll_joint': 2.0,
            'right_hip_yaw_joint': 2.0,
            'right_knee_joint': 4.0,
            'right_ankle_pitch_joint': 2.0,
            'right_ankle_roll_joint': 2.0,

            # Waist
            'waist_yaw_joint': 5.0,
            'waist_roll_joint': 5.0,
            'waist_pitch_joint': 5.0,

            # Arms
            'left_shoulder_pitch_joint': 10.0,
            'left_shoulder_roll_joint': 10.0,
            'left_shoulder_yaw_joint': 10.0,
            'left_elbow_joint': 10.0,
            'left_wrist_roll_joint': 10.0,
            'left_wrist_pitch_joint': 10.0,
            'left_wrist_yaw_joint': 10.0,

            'right_shoulder_pitch_joint': 10.0,
            'right_shoulder_roll_joint': 10.0,
            'right_shoulder_yaw_joint': 10.0,
            'right_elbow_joint': 10.0,
            'right_wrist_roll_joint': 10.0,
            'right_wrist_pitch_joint': 10.0,
            'right_wrist_yaw_joint': 10.0,
        }

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/g1_description/g1_29dof_rev_1_0.urdf'
        name = "g1"
        foot_name = "ankle_roll"
        penalize_contacts_on = ["hip", "knee"]
        terminate_after_contacts_on = ["pelvis"]
        self_collisions = 0
        flip_visual_attachments = False

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.1, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1.0, 3.0]
        push_robots = True
        push_interval_s = 5
        max_push_vel_xy = 1.5

    class rewards(LeggedRobotCfg.rewards):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.78

        class scales(LeggedRobotCfg.rewards.scales):
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -1.0
            base_height = -10.0
            dof_acc = -2.5e-7
            dof_vel = -1e-3
            feet_air_time = 0.0
            collision = 0.0
            action_rate = -0.01
            dof_pos_limits = -5.0
            alive = 0.15
            hip_pos = 0.0
            contact_no_vel = -0.2
            feet_swing_height = -20.0
            contact = 0.18


class G1_29DOFRoughCfgPPO(LeggedRobotCfgPPO):

    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.8
        actor_hidden_dims = [32]
        critic_hidden_dims = [32]
        activation = 'elu'
        rnn_type = 'lstm'
        rnn_hidden_size = 64
        rnn_num_layers = 1

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "ActorCriticRecurrent"
        max_iterations = 10000
        run_name = ''
        experiment_name = 'g1_29dof'
