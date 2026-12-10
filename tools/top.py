"""Live terminal view of a host-events run.

Usage:
    python tools/top.py <probe.out> [--interval S] [--window S]
    python tools/top.py <probe.out> --replay [--speed X] [--plain]

Follow the probe.out file of a running `scripts/run.sh host-events` run from a
second terminal. The view refreshes every --interval seconds and shows:

  - engine steps over the last --window seconds: steps per second, batch
    size, step time, the share of the step spent waiting for the GPU, and the
    launches, graph replays, and input copies per step (T2 to T5);
  - the most recent steps, with the batch size seen on the GPU side and the
    number of client connections that got data after the step (T1);
  - every open connection: chunks sent, time to the first chunk, token rate,
    and the longest gap between two chunks;
  - the kernels launched outside CUDA graphs in the window.

--replay plays a finished file in its own time. Start-up is skipped until the
first client connection, then events are paced by their timestamps. --plain
prints frames one after another instead of redrawing the screen, without
colors. --ascii draws the tables with ASCII characters.

Only the standard library is used. c++filt is used for kernel names when it is
installed.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, deque

LAUNCH = {"launch", "launch_ex"}
SYNC_ENTER = {"event_sync_enter", "stream_sync_enter"}
SYNC_EXIT = {"event_sync_exit", "stream_sync_exit"}


# ---------------------------------------------------------------- helpers --

def pct(values, p):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def fmt(value, spec, empty="-"):
    return empty if value is None else format(value, spec)


STYLES = {"bold": "1", "dim": "2", "green": "32", "yellow": "33", "red": "31",
          "title": "1;36", "head": "1", "bar": "7"}
BOX_UNICODE = "┌┬┐├┼┤└┴┘─│"
BOX_ASCII = "+++++++++-|"
LOOK = {"color": False, "box": BOX_UNICODE}


class Cell:
    """A table cell with an optional style from STYLES."""

    __slots__ = ("text", "style")

    def __init__(self, text, style=None):
        self.text = str(text)
        self.style = style


def paint(text, style):
    if not LOOK["color"] or not style:
        return text
    return f"\x1b[{STYLES[style]}m{text}\x1b[0m"


def table(rows, headers=None, aligns=None):
    """Format rows as a framed table. aligns holds '<' or '>' per column."""
    b = LOOK["box"]
    rows = [[c if isinstance(c, Cell) else Cell(c) for c in r] for r in rows]
    ncol = len(headers) if headers else len(rows[0])
    aligns = aligns or ["<"] * ncol
    widths = [len(h) for h in headers] if headers else [0] * ncol
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c.text))

    def rule(left, mid, right):
        return b[left] + b[mid].join(b[9] * (w + 2) for w in widths) + b[right]

    def line(cells, style=None):
        parts = [" " + paint(format(c.text, f"{a}{w}"), style or c.style) + " "
                 for c, a, w in zip(cells, aligns, widths)]
        return b[10] + b[10].join(parts) + b[10]

    out = [rule(0, 1, 2)]
    if headers:
        out.append(line([Cell(h) for h in headers], "head"))
        out.append(rule(3, 4, 5))
    out += [line(r) for r in rows]
    out.append(rule(6, 7, 8))
    return out


def title(name, detail=""):
    return paint(name, "title") + (" " + paint(detail, "dim") if detail else "")


class Names:
    """Kernel names, demangled with c++filt in batches when it is available."""

    def __init__(self):
        self.raw = {}       # function or kernel handle -> mangled name
        self.kernel = {}    # CUkernel handle -> mangled name
        self.short = {}     # mangled name -> short readable name
        self.cxxfilt = shutil.which("c++filt")

    def add_func(self, handle, name):
        self.raw[handle] = name

    def add_kernel(self, handle, name):
        self.kernel[handle] = name
        self.raw[handle] = name

    def add_kernel_func(self, kernel, func):
        if kernel in self.kernel:
            self.raw[func] = self.kernel[kernel]

    def resolve(self, handles):
        todo = [self.raw[h] for h in handles if h in self.raw and self.raw[h] not in self.short]
        todo = list(dict.fromkeys(todo))
        demangled = todo
        if todo and self.cxxfilt:
            try:
                res = subprocess.run([self.cxxfilt], input="\n".join(todo) + "\n",
                                     capture_output=True, text=True, timeout=5)
                lines = res.stdout.splitlines()
                if len(lines) == len(todo):
                    demangled = lines
            except (OSError, subprocess.SubprocessError):
                pass
        for mangled, name in zip(todo, demangled):
            # The probe keeps 64 bytes of a name, so long names arrive cut off
            # and c++filt returns them unchanged.
            self.short[mangled] = shorten(name) if name != mangled else read_mangled(mangled)
        return {h: self.short.get(self.raw.get(h), f"? {h:#x}") for h in handles}


SKIP_HINTS = {"at", "c10", "native", "vllm", "std", "detail", "cuda", "Half", "BFloat16", "enable", "enable_if"}


def read_mangled(name):
    """Readable form of a (possibly cut off) Itanium mangled name.

    _ZN2at6native29vectorized_elementwise_kernelILi2ENS0_11FillFunc becomes
    at::native::vectorized_elementwise_kernel [FillFunc].
    """
    if not name.startswith("_Z"):
        return name
    pos = 3 if name.startswith("_ZN") else 2
    parts = []
    while pos < len(name):
        m = re.match(r"(\d+)", name[pos:])
        if not m:
            break
        n = int(m.group(1))
        start = pos + len(m.group(1))
        parts.append(name[start:start + n])
        pos = start + n
        if not name.startswith("_ZN"):
            break
    if not parts:
        return name
    hints = []
    rest = name[pos:]
    i = 0
    while True:
        m = re.compile(r"\d+").search(rest, i)
        if not m:
            break
        i = m.end()
        if re.search(r"(L[a-z]|[ST])$", rest[: m.start()]):
            continue  # a literal (Li128E) or a back reference (S0_, T1_)
        word = rest[m.end(): m.end() + int(m.group())]
        if not re.fullmatch(r"[A-Za-z_]\w*", word):
            continue
        i = m.end() + len(word)  # do not look for names inside this one
        if len(word) > 3 and word not in SKIP_HINTS and word not in hints:
            hints.append(word)
    base = "::".join(parts)
    return base + (f" [{', '.join(hints[:2])}]" if hints else "")


def shorten(name):
    """Drop the return type and the parameter list of a demangled name."""
    if name.startswith("void "):
        name = name[5:]
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        c = name[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                name = name[:i]
                break
    return name


# ------------------------------------------------------------------ state --

class Conn:
    def __init__(self, ts, handle, obj):
        self.handle = handle
        self.obj = obj
        self.t_accept = ts
        self.port = None
        self.sends = 0
        self.t_first = None
        self.t_last = None
        self.max_gap = 0
        self.recent = deque()  # data send times inside the window
        self.t_close = None


class Step:
    __slots__ = ("t_start", "t_end", "wait", "n", "launch", "graph", "htod", "ports", "joined")

    def __init__(self, t_start):
        self.t_start = t_start
        self.t_end = None
        self.wait = 0
        self.n = 0
        self.launch = 0
        self.graph = 0
        self.htod = 0
        self.ports = set()
        self.joined = 0


class State:
    def __init__(self, window_ns):
        self.window = window_ns
        self.names = Names()
        self.launches_by_pid = Counter()
        self.engine = None
        self.api = None
        self.t_first_event = None
        self.t_serving = None
        self.now = 0
        self.n_events = 0
        self.event_times = deque()
        # engine steps
        self.cur = None
        self.dtoh = 0
        self.sync_enter = None
        self.steps = deque(maxlen=5000)
        self.n_steps = 0
        self.htod_hist = Counter()
        self.recent_launches = deque()  # (ts, function handle) outside graphs
        # connections
        self.by_handle = {}
        self.by_obj = {}
        self.closed = deque(maxlen=200)
        self.n_conns = 0

    def feed(self, ts, pid, ev, a0, a1, a2):
        self.n_events += 1
        self.now = max(self.now, ts)
        if self.t_first_event is None:
            self.t_first_event = ts
        self.event_times.append(ts)

        if ev in LAUNCH or ev == "graph_launch":
            self.launches_by_pid[pid] += 1
            if self.engine is None or self.launches_by_pid[pid] > self.launches_by_pid[self.engine]:
                self.engine = pid
        if pid == self.engine:
            self.feed_engine(ts, ev, a0, a1)
        if ev in ("accept", "peer", "send", "close"):
            self.feed_conn(ts, pid, ev, a0, a1, a2)

    def feed_engine(self, ts, ev, a0, a1):
        if self.cur is None:
            self.cur = Step(ts)
        cur = self.cur
        if ev in LAUNCH:
            cur.launch += 1
            self.recent_launches.append((ts, a0))
        elif ev == "graph_launch":
            cur.graph += 1
        elif ev == "memcpy_htod":
            cur.htod += 1
        elif ev == "memcpy_dtoh":
            self.dtoh = a1
        elif ev in SYNC_ENTER:
            self.sync_enter = ts
        elif ev in SYNC_EXIT and self.dtoh and self.sync_enter is not None:
            cur.t_end = ts
            cur.wait = ts - self.sync_enter
            cur.n = self.dtoh // 8
            self.htod_hist[cur.htod] += 1
            self.steps.append(cur)
            self.n_steps += 1
            # The next step starts at its first event, so idle time between
            # steps is not counted.
            self.cur = None
            self.dtoh = 0
            self.sync_enter = None

    def feed_conn(self, ts, pid, ev, a0, a1, a2):
        if ev == "accept":
            self.api = pid
            if self.t_serving is None:
                self.t_serving = ts
            c = Conn(ts, a0, a2)
            self.by_handle[a0] = c
            self.by_obj[a2] = c
            self.n_conns += 1
        elif ev == "peer" and a0 in self.by_handle:
            self.by_handle[a0].port = a1
        elif ev == "send" and a0 in self.by_obj:
            c = self.by_obj[a0]
            c.sends += 1
            if c.sends == 1:
                return  # HTTP response head, written before the engine runs the request
            if c.t_first is None:
                c.t_first = ts
                if self.steps:
                    self.steps[-1].joined += 1
            elif c.t_last is not None:
                c.max_gap = max(c.max_gap, ts - c.t_last)
            c.t_last = ts
            c.recent.append(ts)
            if self.steps and c.port is not None:
                self.steps[-1].ports.add(c.port)
        elif ev == "close" and a0 in self.by_handle:
            c = self.by_handle.pop(a0)
            if self.by_obj.get(c.obj) is c:
                self.by_obj.pop(c.obj)
            c.t_close = ts
            self.closed.append(c)

    def trim(self):
        edge = self.now - self.window
        for q in (self.event_times,):
            while q and q[0] < edge:
                q.popleft()
        while self.recent_launches and self.recent_launches[0][0] < edge:
            self.recent_launches.popleft()
        for c in self.by_handle.values():
            while c.recent and c.recent[0] < edge:
                c.recent.popleft()


# ----------------------------------------------------------------- render --

def render(st, args, status, idle=0.0):
    st.trim()
    width, height = shutil.get_terminal_size((110, 45))
    win_s = st.window / 1e9
    t0 = st.t_serving or st.t_first_event or 0
    rel = lambda ts: (ts - t0) / 1e9
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    run = os.path.basename(os.path.dirname(os.path.abspath(args.file))) or args.file
    rate = 0 if idle > win_s else len(st.event_times) / win_s

    # Rows left for the two growing tables after the fixed parts of the frame.
    room = max(6, height - 1 - 33)
    n_steps = max(3, min(8, room // 2))
    max_conn = max(3, room - n_steps)

    head = (f" heidtrace top | {run} | engine pid {st.engine or '-'} | api pid {st.api or '-'} | "
            f"{st.n_events:,} events, {rate:,.0f}/s | {status} ")
    lines = [paint(head.ljust(width)[:width], "bar"), ""]

    # ---- engine summary
    # Once clients connect, start-up steps (warm-up, compilation, graph
    # capture) are left out of the summary.
    recent = [s for s in st.steps if s.t_end >= st.now - st.window
              and (st.t_serving is None or s.t_start >= st.t_serving)]
    durs = [(s.t_end - s.t_start) / 1e6 for s in recent]
    busy = sum(s.t_end - s.t_start for s in recent)
    wait = sum(s.wait for s in recent)
    usual = st.htod_hist.most_common(1)[0][0] if st.htod_hist else None
    p50 = pct(durs, 50)
    v = lambda x: Cell(x, "bold")
    lines.append(title("ENGINE", f"last {win_s:g} s" + ("" if st.t_serving else ", start-up (no client yet)")))
    lines += table([
        ["steps/s", v(fmt(len(recent) / win_s, ".0f")), "batch now", v(recent[-1].n if recent else "-"),
         "batch avg", v(fmt(avg([s.n for s in recent]), ".1f"))],
        ["step ms p50", v(fmt(p50, ".1f")), "step ms p99", v(fmt(pct(durs, 99), ".1f")),
         "step ms max", v(fmt(max(durs) if durs else None, ".1f"))],
        ["GPU wait", v(f"{100 * wait / busy:.0f}%" if busy else "-"),
         "launches/step", v(fmt(avg([s.launch for s in recent]), ".0f")),
         "graphs/step", v(fmt(avg([s.graph for s in recent]), ".1f"))],
        ["H2D/step", v(fmt(avg([s.htod for s in recent]), ".1f")), "H2D plain step", v(fmt(usual, "d")),
         "steps total", v(f"{st.n_steps:,}")],
    ], aligns=["<", ">", "<", ">", "<", ">"])
    lines.append("")

    # ---- recent steps
    rows = []
    prev_n = None
    steps = list(st.steps)[-(n_steps + 1):]
    for i, s in enumerate(steps):
        if i == 0 and len(steps) > n_steps:
            prev_n = s.n
            continue
        note, style = [], "dim"
        if usual is not None and s.htod > usual:
            if s.joined:
                note.append(f"+{s.joined} joined")
                style = "green"
            if prev_n is not None and s.n < prev_n:
                note.append(f"-{prev_n - s.n} left")
                style = "green" if s.joined else "yellow"
            if not note:
                note.append("batch changed")
        if s.graph > 1:
            note.append("piecewise graphs")
        latest = i == len(steps) - 1  # its data may not have been sent yet
        conns = Cell(len(s.ports)) if latest or len(s.ports) == s.n else Cell(f"{len(s.ports)} *", "red")
        dur = (s.t_end - s.t_start) / 1e6
        rows.append([st.n_steps - len(steps) + i, f"{rel(s.t_end):.2f}",
                     Cell(f"{dur:.1f}", "yellow" if p50 and dur > 2 * p50 else None),
                     f"{s.wait / 1e6:.1f}", Cell(s.n, "bold"), conns, s.launch, s.graph, s.htod,
                     Cell(", ".join(note)[:32], style)])
        prev_n = s.n
    lines.append(title("RECENT STEPS", "batch = sequences on the GPU, conns = connections that got data after the step"))
    lines += table(rows, ["step", "t (s)", "ms", "wait ms", "batch", "conns", "launch", "graph", "H2D", "note"],
                   [">", ">", ">", ">", ">", ">", ">", ">", ">", "<"])
    lines.append("")

    # ---- connections
    show = list(st.by_handle.values())
    show += [c for c in st.closed if c.t_close >= st.now - 5_000_000_000]
    show.sort(key=lambda c: c.t_accept)
    rows = []
    for c in show[-max_conn:]:
        is_open = c.t_close is None
        gap_ms = c.max_gap / 1e6 if c.max_gap else None
        rows.append([c.port or "-", Cell("open", "green") if is_open else Cell("closed", "dim"),
                     f"{((c.t_close or st.now) - c.t_accept) / 1e9:.2f}", max(0, c.sends - 1),
                     fmt((c.t_first - c.t_accept) / 1e6 if c.t_first else None, ".0f"),
                     f"{len(c.recent) / win_s:.0f}" if is_open else "-",
                     fmt((st.now - c.t_last) / 1e6 if c.t_last and is_open else None, ".0f"),
                     Cell(fmt(gap_ms, ".0f"), "yellow" if gap_ms and p50 and gap_ms > 2 * p50 else None)])
    detail = f"{len(st.by_handle)} open, {st.n_conns} accepted"
    if len(show) > max_conn:
        detail += f", last {max_conn} shown"
    lines.append(title("CONNECTIONS", detail))
    lines += table(rows, ["port", "state", "age (s)", "chunks", "first ms", "chunks/s", "since last ms",
                          "max gap ms"], [">", "<", ">", ">", ">", ">", ">", ">"])
    lines.append("")

    # ---- kernels outside graphs
    counts = Counter(h for _, h in st.recent_launches)
    top = counts.most_common(5)
    names = st.names.resolve([h for h, _ in top])
    name_w = max(20, width - 16)
    lines.append(title("KERNELS OUTSIDE CUDA GRAPHS", f"last {win_s:g} s, {sum(counts.values()):,} launches"))
    lines += table([[n, names[h][:name_w]] for h, n in top], ["count", "kernel"], [">", "<"])

    return "\n".join(lines[: max(height - 1, 10)])


# ------------------------------------------------------------------- main --

def open_wait(path):
    while not os.path.exists(path):
        print(f"waiting for {path} ...", end="\r", flush=True)
        time.sleep(0.5)
    return open(path)


def parse(line, st):
    parts = line.rstrip("\n").split(",", 9)
    if len(parts) < 9 or parts[0] == "ts_ns":
        return None
    try:
        ts, pid, ev = int(parts[0]), int(parts[1]), parts[3]
        a0, a1, a2 = int(parts[5], 16), int(parts[6], 16), int(parts[7], 16)
    except ValueError:
        return None
    if ev in ("func_name", "kernel_name", "kernel_func"):
        name = parts[9] if len(parts) > 9 else ""
        if ev == "func_name":
            st.names.add_func(a0, name)
        elif ev == "kernel_name":
            st.names.add_kernel(a0, name)
        else:
            st.names.add_kernel_func(a0, a1)
        return None
    return ts, pid, ev, a0, a1, a2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file", help="probe.out of a host-events run")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh period in seconds")
    ap.add_argument("--window", type=float, default=1.0, help="averaging window in seconds")
    ap.add_argument("--replay", action="store_true", help="play a finished file in its own time")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--plain", action="store_true", help="print frames instead of redrawing")
    ap.add_argument("--ascii", action="store_true", help="draw tables with ASCII characters")
    ap.add_argument("--no-color", action="store_true", help="do not use colors")
    args = ap.parse_args()

    st = State(int(args.window * 1e9))
    tty = sys.stdout.isatty() and not args.plain
    LOOK["color"] = tty and not args.no_color
    LOOK["box"] = BOX_ASCII if args.ascii else BOX_UNICODE
    f = open_wait(args.file)
    carry = ""
    last_render = 0.0
    last_event_wall = time.monotonic()
    base = None  # (event ts, wall time) for replay pacing

    def draw(status):
        nonlocal last_render
        idle = 0.0 if args.replay else time.monotonic() - last_event_wall
        frame = render(st, args, status, idle)
        if tty:
            sys.stdout.write("\x1b[H\x1b[2J" + frame + "\n")
        else:
            sys.stdout.write(frame + "\n" + "-" * 40 + "\n")
        sys.stdout.flush()
        last_render = time.monotonic()

    def status():
        if args.replay:
            return f"REPLAY x{args.speed:g}" if st.t_serving else "REPLAY (skipping start-up)"
        idle = time.monotonic() - last_event_wall
        return "LIVE" if idle < 2 else f"LIVE, no events for {idle:.0f} s"

    if tty:
        sys.stdout.write("\x1b[?25l")  # hide the cursor
    try:
        while True:
            chunk = f.readline()
            if chunk:
                carry += chunk
                if not carry.endswith("\n"):
                    continue
                line, carry = carry, ""
                ev = parse(line, st)
                if ev is None:
                    continue
                last_event_wall = time.monotonic()
                if args.replay and st.t_serving is not None:
                    if base is None:
                        base = (ev[0], time.monotonic())
                    target = base[1] + (ev[0] - base[0]) / 1e9 / args.speed
                    while time.monotonic() < target:
                        if time.monotonic() - last_render >= args.interval:
                            draw(status())
                        time.sleep(min(0.02, max(0.0, target - time.monotonic())))
                st.feed(*ev)
            elif args.replay:
                draw("REPLAY finished")
                break
            else:
                time.sleep(0.05)
            if time.monotonic() - last_render >= args.interval and (st.t_serving or not args.replay):
                draw(status())
    except KeyboardInterrupt:
        pass
    finally:
        if tty:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
