"""``raiden-sim station``: one simulated station, its 3D view and a command panel.

The station keeps one task world running (:mod:`raiden_sim.live.host`) and
draws it in a viser page. Its panel picks the task and the initial condition
(the task's ID or OOD initial-condition bank, and which of its configurations), and
runs Raiden's commands against the station: each is the same ``rd ... --sim``
process you could start in a terminal (the panel shows the command line), run
in a pseudo-terminal so that the panel's keys reach it as typed keys and Stop
works as Ctrl+C. A command started in a terminal attaches the same way.
"""

from __future__ import annotations

import os
import pty
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from raiden_sim.live import wire
from raiden_sim.live.streams import CORNERS, overlay_html

COMMANDS = ("Teleop", "Record", "Policy", "Serve", "Serve + record", "Calibrate")
CONTROLLERS = {
    "Mouse (viser gizmos)": "viser",
    "Leader arms": "leader",
    "SpaceMouse": "spacemouse",
    "VR (Meta Quest)": "vr",
    "GELLO": "gello",
}
_ANSI = re.compile(
    r"\x1b(\[[0-9;?]*[ -/]*[@-~]|\][^\x07]*(\x07|\x1b\\)|[()][0-9A-B]|[=>])"
)
_LOG_LINES = 18


def rd_executable(name: str = "rd") -> str:
    beside = Path(sys.executable).with_name(name)
    return str(beside) if beside.exists() else (shutil.which(name) or name)


class CommandRunner:
    """One ``rd`` process at a time, in a pseudo-terminal."""

    def __init__(self, on_output: Callable[[], None]):
        self._on_output = on_output
        self._proc: subprocess.Popen | None = None
        self._master: int | None = None
        self.argv: list[str] = []
        self.lines: deque[str] = deque(maxlen=400)
        self._partial = ""
        self.exit_code: int | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, argv: list[str], cwd: Path) -> None:
        if self.running:
            raise RuntimeError("a command is already running")
        master, slave = pty.openpty()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "COLUMNS": "110", "TERM": "xterm"}
        self._proc = subprocess.Popen(
            argv,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            cwd=str(cwd),
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        os.close(slave)
        self._master, self.argv, self.exit_code = master, argv, None
        self.lines.clear()
        self.lines.append("$ " + shlex.join([Path(argv[0]).name, *argv[1:]]))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        master, proc = self._master, self._proc
        while True:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    data = os.read(master, 4096)
                except OSError:
                    data = b""
                if not data:
                    break
                self._take(data.decode(errors="replace"))
            elif proc.poll() is not None:
                break
        self.exit_code = proc.wait()
        if self._partial:
            self.lines.append(self._partial)
            self._partial = ""
        self.lines.append(f"[exited with {self.exit_code}]")
        try:
            os.close(master)
        except OSError:
            pass
        self._on_output()

    def _take(self, text: str) -> None:
        text = _ANSI.sub("", text).replace("\r\n", "\n")
        parts = (self._partial + text).split("\n")
        self._partial = parts.pop()
        for line in parts:
            self.lines.append(line.rsplit("\r", 1)[-1])
        # a progress line rewritten with \r: keep only its latest state
        self._partial = self._partial.rsplit("\r", 1)[-1]
        self._on_output()

    def send(self, keys: str) -> None:
        if self.running and self._master is not None:
            os.write(self._master, keys.encode())

    def stop(self) -> None:
        """Ctrl+C (the command's own stop), then SIGTERM and SIGKILL if it hangs."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return

        def _escalate() -> None:
            for sig, wait in ((signal.SIGINT, 15.0), (signal.SIGTERM, 5.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    return
                try:
                    proc.wait(timeout=wait)
                    return
                except subprocess.TimeoutExpired:
                    continue
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        threading.Thread(target=_escalate, daemon=True).start()

    def tail(self, n: int = _LOG_LINES) -> list[str]:
        out = list(self.lines)[-n:]
        if self._partial:
            out = (out + [self._partial])[-n:]
        return out


def _next_run(root: Path) -> Path:
    """``root/NNNN``, the first number not taken: ``rd serve --record-dir`` writes
    into the folder it is given, so each run gets its own."""
    taken = set()
    if root.is_dir():
        taken = {int(p.name) for p in root.glob("[0-9]" * 4) if p.is_dir()}
    n = next(i for i in range(len(taken) + 1) if i not in taken)
    return root / f"{n:04d}"


def _station_task_name(task) -> str:
    """The name Raiden records under: the task's station task, else CamelCase."""
    if task.station_tasks:
        return task.station_tasks[0]
    return "".join(p.capitalize() for p in task.name.split("_"))


class SimStation:
    """The station: its world, its socket, its page and its command runner."""

    def __init__(
        self,
        options: dict[str, str],
        *,
        host: str = "127.0.0.1",
        port: int = 8090,
        data_dir: Path | None = None,
    ):
        import viser

        from raiden_sim.backend import _config_dir

        self.options = {k: v for k, v in options.items() if k not in ("viewer",)}
        self.host, self.port = host, port
        self.config_dir = _config_dir(self.options)
        self.socket = wire.socket_path(self.config_dir)
        self.data_dir = Path(data_dir or Path.cwd() / "data").resolve()
        self.server = viser.ViserServer(
            host=host, port=port, label="raiden-sim station"
        )
        self.server.scene.set_up_direction("+z")
        self.port = (
            self.server.get_port()
        )  # viser moves to a free port if this one is taken
        self.runner = CommandRunner(self._refresh_log)
        self.backend = None
        from raiden_sim.live.streams import CameraStreams

        self._loading = threading.Lock()
        self.streams = CameraStreams(
            lambda: None if self._loading.locked() else self.backend,
            host=host,
            port=self.port + 1,
        )
        self._overlay = {"show": True, "corner": "bottom left", "width": 560}
        self.viewer = None
        self.host_ = None
        self._gui: dict[str, Any] = {}
        self._status_note = ""
        from raiden_sim.taskspec import list_tasks, load_task

        tasks = [load_task(n) for n in list_tasks()]
        self.tasks = [t.name for t in tasks if t.station_tasks] + [
            t.name for t in tasks if not t.station_tasks
        ]
        self._load(options.get("task", "hang_mugs"), "id", int(options.get("seed", 0)))

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # -- world --------------------------------------------------------------------
    def _load(self, task: str, bank: str, index: int) -> None:
        """Build ``task``'s world (about 15 s) and rebuild the page around it."""
        from raiden_sim.backend import SimBackend
        from raiden_sim.live.host import StationHost
        from raiden_sim.live.viewer import Viewer

        with self._loading:
            self._teardown()
            self.server.scene.reset()
            self.server.gui.reset()
            self.server.gui.add_markdown(f"**Loading {task}…**")
            backend = SimBackend(
                {**self.options, "task": task, "seed": str(index), "viewer": "false"}
            )
            if bank in backend.ic_banks() and backend.ic_bank() != bank:
                backend.use_ic_bank(bank)
                backend.place_ic(index)
            self.server.gui.reset()
            self.backend = backend
            self._build_gui()
            # The floating camera window shows the cameras: no small feeds in the panel.
            self.viewer = Viewer(
                backend,
                self.host,
                self.port,
                server=self.server,
                feeds=False,
            )
            backend.viewer = self.viewer  # viser_server() for standalone tools
            self.host_ = StationHost(backend, self.socket)
            self.host_.on_change = self._refresh_status
            self._refresh_status()

    def _teardown(self) -> None:
        if self.host_ is not None:
            self.host_.close()
            self.host_ = None
        if self.backend is not None:
            self.backend.close()  # stops the viewer's threads, not the server
            self.backend = None
            self.viewer = None

    def close(self) -> None:
        self.runner.stop()
        deadline = time.time() + 20
        while self.runner.running and time.time() < deadline:
            time.sleep(0.2)
        self._teardown()
        self.streams.close()
        self.server.stop()

    # -- page ---------------------------------------------------------------------
    def _build_gui(self) -> None:
        gui, b = self.server.gui, self.backend
        g = self._gui
        g.clear()
        # The floating camera window: fixed over the 3D view, outside the panel's folders
        # (a collapsed folder would unmount it).
        g["overlay"] = gui.add_html("")
        with gui.add_folder("Station"):
            g["status"] = gui.add_markdown("")
            g["task"] = gui.add_dropdown("Task", self.tasks, initial_value=b.task.name)
            g["load"] = gui.add_button("Load task")
            g["load"].on_click(lambda _: self._on_load())
            g["pause"] = gui.add_button("Pause simulation")
            g["pause"].on_click(lambda _: self._on_pause(True))
            g["resume"] = gui.add_button("Resume simulation", visible=False)
            g["resume"].on_click(lambda _: self._on_pause(False))
            banks = b.ic_banks()
            if banks:
                labels = {"id": "ID", "ood": "OOD"}
                g["bank"] = gui.add_dropdown(
                    "IC bank",
                    [labels[k] for k in banks],
                    initial_value=labels[b.ic_bank() or "id"],
                )
                g["bank"].on_update(lambda _: self._on_bank())
                ids = b.ic_ids()
                g["ic"] = gui.add_dropdown(
                    "IC", ids, initial_value=ids[b.seed % len(ids)]
                )
            else:
                g["ic"] = gui.add_number("Layout seed", b.seed, step=1)
            g["place"] = gui.add_button("Place IC")
            g["place"].on_click(lambda _: self._on_place(0))
            g["next"] = gui.add_button("Next IC")
            g["next"].on_click(lambda _: self._on_place(1))
            g["repeat"] = gui.add_dropdown(
                "Each new episode", ["next IC", "same IC"], initial_value="next IC"
            )
            g["repeat"].on_update(
                lambda _: setattr(b, "ic_repeat", g["repeat"].value == "same IC")
            )
        with gui.add_folder("Camera window"):
            o = self._overlay
            g["ov_show"] = gui.add_checkbox("Show", o["show"])
            g["ov_corner"] = gui.add_dropdown(
                "Position", list(CORNERS), initial_value=o["corner"]
            )
            for name in ("ov_show", "ov_corner"):
                g[name].on_update(lambda _: self._refresh_overlay())
        self._refresh_overlay()
        with gui.add_folder("Commands"):
            g["command"] = gui.add_dropdown("Command", COMMANDS, initial_value="Teleop")
            g["control"] = gui.add_dropdown(
                "Controller", list(CONTROLLERS), initial_value=next(iter(CONTROLLERS))
            )
            g["teacher"] = gui.add_text("Operator", "sim operator")
            g["port"] = gui.add_number("Serve port", 8765, step=1)
            g["action"] = gui.add_dropdown(
                "Action type", ["ee_pose", "joint"], initial_value="ee_pose"
            )
            from raiden_sim.policy import MODELS

            models = list(MODELS)
            g["model"] = gui.add_dropdown("Model", models, initial_value=models[0])
            g["server"] = gui.add_text("Model server", "localhost:8000")
            g["wrists"] = gui.add_checkbox("Wrist hand-eyes too", False)
            g["extra"] = gui.add_text("Extra arguments", "")
            g["line"] = gui.add_markdown("")
            g["run"] = gui.add_button("Run")
            g["run"].on_click(lambda _: self._on_run())
            g["stop"] = gui.add_button("Stop (Ctrl+C)")
            g["stop"].on_click(lambda _: self.runner.stop())
            g["keys"] = {
                label: gui.add_button(label)
                for label in (
                    "Enter (start / success)",
                    "f (failure)",
                    "q (end session)",
                )
            }
            for label, key in zip(g["keys"], ("\n", "f", "q")):
                g["keys"][label].on_click(lambda _, k=key: self.runner.send(k))
            g["log"] = gui.add_markdown("")
            for name in (
                "command",
                "control",
                "teacher",
                "port",
                "action",
                "wrists",
                "model",
                "server",
                "extra",
            ):
                g[name].on_update(lambda _: self._refresh_command())
        self._refresh_command()

    def _refresh_overlay(self) -> None:
        g, o = self._gui, self._overlay
        if "ov_show" in g:
            o.update(show=g["ov_show"].value, corner=g["ov_corner"].value)
        g["overlay"].visible = o["show"]
        g["overlay"].content = overlay_html(
            self.streams.url,
            list(self.backend.world.cameras),
            width=o["width"],
            corner=o["corner"],
            stream_width=min(1280, max(320, o["width"])),
        )

    def _command_argv(self) -> list[str] | None:
        g, b = self._gui, self.backend
        command = g["command"].value
        sim = ["--sim"]
        default_cfg = Path.home() / ".config" / "raiden" / "sim"
        if self.config_dir != default_cfg:
            sim += ["--sim-config-dir", str(self.config_dir)]
        control = CONTROLLERS[g["control"].value]
        if command == "Teleop":
            argv = ["teleop", *sim, "--control", control]
        elif command == "Record":
            argv = [
                "record",
                *sim,
                "--control",
                control,
                "--data-dir",
                str(self.data_dir),
                "--task",
                _station_task_name(b.task),
                "--teacher",
                g["teacher"].value or "sim operator",
            ]
        elif command in ("Serve", "Serve + record"):
            argv = [
                "serve",
                *sim,
                "--port",
                str(int(g["port"].value)),
                "--action-type",
                g["action"].value,
            ]
            if command == "Serve + record":
                argv += ["--record-dir", str(_next_run(self.data_dir / "served"))]
        elif command == "Policy":
            argv = [
                "policy",
                "--model",
                g["model"].value,
                "--server",
                g["server"].value.strip() or "localhost:8000",
            ]
            if self.config_dir != default_cfg:  # this station, not the default one
                argv += ["--config-dir", str(self.config_dir)]
            extra = g["extra"].value.strip()
            return [
                rd_executable("raiden-sim"),
                *argv,
                *(shlex.split(extra) if extra else []),
            ]
        elif command == "Calibrate":
            argv = ["calibrate", *sim, "--method", "fidex"]
            if g["wrists"].value:
                argv.append("--update-wrists")
        else:
            return None
        extra = g["extra"].value.strip()
        if extra:
            argv += shlex.split(extra)
        return [rd_executable(), *argv]

    def _refresh_command(self) -> None:
        g = self._gui
        if not g:
            return
        command = g["command"].value
        g["control"].visible = command in ("Teleop", "Record")
        g["teacher"].visible = command == "Record"
        g["port"].visible = g["action"].visible = command in ("Serve", "Serve + record")
        g["wrists"].visible = command == "Calibrate"
        for name in ("model", "server"):
            g[name].visible = command == "Policy"
        for button in g["keys"].values():
            button.visible = command == "Record"
        argv = self._command_argv()
        if argv:
            line = shlex.join([Path(argv[0]).name, *argv[1:]])
            g["line"].content = f"In a terminal:\n```\n{line}\n```"
        self._refresh_log()

    def _refresh_log(self) -> None:
        g = self._gui
        if not g or "log" not in g:
            return
        tail = self.runner.tail()
        g["log"].content = "```\n" + "\n".join(tail or ["(no command yet)"]) + "\n```"
        running = self.runner.running
        g["run"].disabled = running
        g["stop"].disabled = not running
        self._refresh_status()

    def _refresh_status(self) -> None:
        g, b, h = self._gui, self.backend, self.host_
        if not g or b is None:
            return
        cond = getattr(b, "_layout_condition", None) or {}
        ic = (
            cond.get("configuration")
            or cond.get("condition")
            or f"seed {b._layout_seed}"
        )
        bank = (b.ic_bank() or "").upper()
        clients = h.clients() if h is not None else []
        attached = (
            "\n".join(
                f"- `{c['command']}` (pid {c['pid']})"
                + (f", arms: {', '.join(c['arms'])}" if c["arms"] else "")
                for c in clients
            )
            or "- none"
        )
        upcoming = b.seed + (0 if b.ic_repeat else b._episode)
        ids = b.ic_ids()
        nxt = ids[upcoming % len(ids)] if ids else f"seed {upcoming}"
        paused = " · **paused**" if b.physics.paused else ""
        g["status"].content = (
            f"**{b.task.name}** · now: IC **{ic}** {bank}{paused}\n\n"
            f"Next episode starts from **{nxt}**\n\n"
            f"Attached commands:\n{attached}\n\n{self._status_note}"
        )
        busy = bool(clients)
        for name in ("task", "load", "bank", "ic", "place", "next"):
            if name in g:
                g[name].disabled = busy

    # -- actions --------------------------------------------------------------------
    def _note(self, text: str) -> None:
        self._status_note = text
        self._refresh_status()

    def _on_pause(self, pause: bool) -> None:
        """Freeze the physics (the cameras keep showing the frozen scene) or go on in real time."""
        b, g = self.backend, self._gui
        if b is None:
            return
        if pause:
            b.physics.pause()
        else:
            b.physics.resume()
        g["pause"].visible, g["resume"].visible = not pause, pause
        self._refresh_status()

    def _on_load(self) -> None:
        if self.host_ is not None and self.host_.busy():
            self._note("Stop the attached commands before switching tasks.")
            return
        task = self._gui["task"].value
        threading.Thread(target=self._load_safely, args=(task,), daemon=True).start()

    def _load_safely(self, task: str) -> None:
        try:
            self._load(task, "id", 0)
        except Exception as error:  # keep the station up
            self._note(f"Could not load {task}: {error}")

    def _on_bank(self) -> None:
        g, b = self._gui, self.backend
        kind = {"ID": "id", "OOD": "ood"}[g["bank"].value]
        if b.ic_bank() == kind:
            return
        b.use_ic_bank(kind)
        ids = b.ic_ids()
        g["ic"].options = ids
        g["ic"].value = ids[0]
        self._on_place(0)

    def _on_place(self, step: int) -> None:
        g, b = self._gui, self.backend
        if self.host_ is not None and self.host_.busy():
            self._note("A command holds the arms; stop it to place another IC.")
            return
        if "bank" in g:
            ids = b.ic_ids()
            index = (ids.index(g["ic"].value) + step) % len(ids)
            g["ic"].value = ids[index]
        else:
            index = int(g["ic"].value) + step
            g["ic"].value = index
        b.place_ic(index)
        self._note("")

    def _on_run(self) -> None:
        argv = self._command_argv()
        if argv is None:
            return
        try:
            self.runner.start(argv, cwd=self.data_dir.parent)
        except Exception as error:
            self._note(f"Could not start: {error}")
        self._refresh_log()


def run_station(options: dict[str, str], *, host: str, port: int, data_dir) -> None:
    from raiden_sim.backend import _config_dir
    from raiden_sim.live.host import live_station

    path = wire.socket_path(_config_dir(options))
    if live_station(path):
        sys.exit(f"A sim station is already running ({path}).")
    station = SimStation(options, host=host, port=port, data_dir=data_dir)
    print(
        f"[station] {station.backend.task.name} at {station.url}; "
        "`rd <command> --sim` started anywhere attaches to this station. Ctrl+C stops it.",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
            if station.backend is not None and not station._loading.locked():
                station.backend.check()
    except KeyboardInterrupt:
        pass
    finally:
        station.close()
