"""The demo server runs one turn at a time and streams the real count, on small stand-in readers."""

import json
from http.client import HTTPConnection
from threading import Event, Thread

import pytest

RACERS = [{"key": "fast", "name": "Fast", "auroc": 84.0, "megabytes": 0.4, "expected": 10}]


@pytest.fixture
def serve(load_script):
    """Return a function that starts the server on a free port and gives back a GET function."""
    script = load_script("run_demo")
    servers = []

    def start(readers, seconds=0.02):
        server = script.make_server(readers, RACERS, seconds=seconds, port=0)
        servers.append(server)
        Thread(target=server.serve_forever, daemon=True).start()

        def get(path):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.read()
        return get

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_the_streamed_final_count_is_the_number_of_ecgs_read(serve):
    reads = []
    get = serve({"fast": lambda: reads.append(1)})

    status, body = get("/turns/fast")

    last = json.loads(body.splitlines()[-1])
    assert status == 200
    # The read that runs past the end of the turn is made but not counted.
    assert last == {"elapsed": 0.02, "count": len(reads) - 1}


def test_the_page_gets_the_turn_length_and_the_racers(serve):
    get = serve({"fast": lambda: None})

    status, body = get("/race.json")

    assert (status, json.loads(body)) == (200, {"seconds": 0.02, "racers": RACERS})


def test_an_unknown_model_is_not_found(serve):
    assert serve({"fast": lambda: None})("/turns/slow")[0] == 404


def test_a_second_turn_is_refused_while_one_is_running(serve):
    started, release = Event(), Event()

    def read():
        started.set()
        release.wait(5)

    get = serve({"fast": read})
    first = Thread(target=get, args=("/turns/fast",))
    first.start()
    started.wait(5)

    status, _ = get("/turns/fast")
    release.set()
    first.join(5)

    assert status == 409


def test_a_missing_teacher_is_refused_before_any_model_loads(load_script, tmp_path, capsys):
    script = load_script("run_demo")

    with pytest.raises(SystemExit):
        script.main(["--teacher", str(tmp_path / "none.pt")])

    assert "--public-teacher" in capsys.readouterr().err
