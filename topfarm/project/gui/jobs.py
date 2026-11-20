"""BackgroundJob: run one slow call in a thread while the page stays responsive.

The thread never touches a widget. It only stores progress events and the outcome; the app
reads them in a periodic callback, on the thread that owns the widgets.
"""

import threading


class BackgroundJob:
    def __init__(self):
        self.thread = None
        self.cancel_event = threading.Event()
        self.events = []    # progress dicts, appended by the worker thread
        self.result = None
        self.error = None   # "ExceptionName: message" when the call raised

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, work):
        """Call work(progress, cancel_event) in a thread; what it returns becomes self.result."""
        if self.running:
            raise RuntimeError("A job is already running.")
        self.cancel_event = threading.Event()
        self.events, self.result, self.error = [], None, None

        def target():
            try:
                self.result = work(self.events.append, self.cancel_event)
            except Exception as exc:  # shown in the page instead of lost in the server log
                self.error = f"{type(exc).__name__}: {exc}"

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def cancel(self):
        self.cancel_event.set()
