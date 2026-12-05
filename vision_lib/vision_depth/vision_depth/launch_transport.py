"""Configure the RMW shared by the camera and viewer launch files."""

from launch.actions import SetEnvironmentVariable

DEFAULT_TRANSPORT = 'zenoh'
TRANSPORT_CHOICES = (DEFAULT_TRANSPORT, 'inherit', 'fastdds_shm')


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
