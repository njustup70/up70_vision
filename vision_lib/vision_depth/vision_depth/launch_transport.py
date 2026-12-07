"""Configure the RMW and ROS_DOMAIN_ID shared by camera and viewer launch files."""

from launch.actions import SetEnvironmentVariable

DEFAULT_TRANSPORT = 'zenoh'
TRANSPORT_CHOICES = (DEFAULT_TRANSPORT, 'inherit', 'fastdds_shm')
DEFAULT_ARM_DOMAIN_ID = '74'


def domain_actions(domain_id):
    """Pin ROS_DOMAIN_ID to an explicit integer (0..232) or keep parent env via 'inherit'."""
    value = str(domain_id).strip()
    if value.lower() == 'inherit':
        return []
    if not value.isdigit() or not (0 <= int(value) <= 232):
        raise ValueError(f'ros_domain_id={domain_id!r}; expected inherit or an integer in 0..232')
    return [SetEnvironmentVariable('ROS_DOMAIN_ID', str(int(value)))]


def transport_actions(transport, shm_profile=None):
    """Select Zenoh, inherit the parent environment, or configure Fast DDS SHM fallback."""
    if transport not in TRANSPORT_CHOICES:
        raise ValueError(f'transport={transport!r}; expected {TRANSPORT_CHOICES}')
    if transport == 'inherit':
        return []
    if transport == 'zenoh':
        return [SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_zenoh_cpp')]
    if not shm_profile:
        raise ValueError('shm_profile is required when transport=fastdds_shm')
    return [
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', str(shm_profile)),
        SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'),
    ]
