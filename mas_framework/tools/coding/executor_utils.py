#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import multiprocessing
import queue
import traceback
from threading import Thread

def timeout_handler(_, __):
    raise TimeoutError()


def to_jsonl(dict_data, file_path):
    with open(file_path, 'a') as file:
        json_line = json.dumps(dict_data)
        file.write(json_line + os.linesep)


class PropagatingThread(Thread):
    def run(self):
        self.exc = None
        try:
            if hasattr(self, '_Thread__target'):
                # Thread uses name mangling prior to Python 3.
                self.ret = self._Thread__target(*self._Thread__args, **self._Thread__kwargs)
            else:
                self.ret = self._target(*self._args, **self._kwargs)
        except BaseException as e:
            self.exc = e

    def join(self, timeout=None):
        super(PropagatingThread, self).join(timeout)
        if self.exc:
            raise self.exc
        return self.ret
    

def function_with_timeout(func, args, timeout):
    return function_with_process_timeout(func, args, timeout)


def _process_target(result_queue, func, args):
    try:
        result_queue.put(("ok", func(*args)))
    except BaseException as exc:
        result_queue.put((
            "error",
            type(exc).__name__,
            str(exc),
            traceback.format_exc(),
        ))


def function_with_process_timeout(func, args, timeout):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else multiprocessing
    result_queue = ctx.Queue(maxsize=1)
    process = ctx.Process(target=_process_target, args=(result_queue, func, args))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join(1)
        if process.is_alive():
            process.kill()
            process.join()
        raise TimeoutError()

    try:
        status, *payload = result_queue.get(timeout=1)
    except queue.Empty:
        if process.exitcode == 0:
            return None
        raise RuntimeError(f"Timed execution process exited with code {process.exitcode}")

    if status == "ok":
        return payload[0]

    exc_type, message, child_traceback = payload
    raise RuntimeError(f"{exc_type}: {message}\n{child_traceback}")
    
