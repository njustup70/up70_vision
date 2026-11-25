"""Configure the RMW shared by the camera and viewer launch files."""

from launch.actions import SetEnvironmentVariable

DEFAULT_TRANSPORT = 'zenoh'
TRANSPORT_CHOICES = (DEFAULT_TRANSPORT, 'inherit')


def transport_actions(transport):
    """Select Zenoh or leave the complete parent environment in place."""
    if transport not in TRANSPORT_CHOICES:
        raise ValueError(f'transport={transport!r}; expected {TRANSPORT_CHOICES}')
    if transport == 'inherit':
        return []
    return [SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_zenoh_cpp')]
