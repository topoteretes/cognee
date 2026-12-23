from collections.abc import Callable

from cognee.shared.utils import start_visualization_server


def visualization_server(port) -> Callable[[], Callable[[], None]]:
    """
    Start a visualization server on the specified port.

    It lets you view graph visualizations in a browser without running the Cognee UI
    (``cognee-frontend``). The server is a plain static file server
    (``http.server.SimpleHTTPRequestHandler``) that serves the process's current working
    directory. Write an HTML file into that directory, for example with
    ``await visualize_graph(destination_file_path="graph.html")``, and open
    ``http://localhost:<port>/graph.html``.

    The call is synchronous and returns immediately: the server runs in a daemon thread, so
    your code keeps running and the server stops when the process exits. It binds to all
    interfaces (``0.0.0.0``) and has no authentication, so any host that can reach the port
    can read the served files.

    Args:
        port (int): The port number to run the server on

    Returns:
        callable: A shutdown function that can be called to stop the server. It stops the
            server, frees the port and blocks until the server thread has finished.

    Raises:
        OSError: If the port cannot be bound, for example because it is already in use.
        OverflowError: If port is outside the range 0-65535.
        TypeError: If port is not an integer.
    """
    return start_visualization_server(port=port)
