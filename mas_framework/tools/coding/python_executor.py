#!/usr/bin/env python
# -*- coding: utf-8 -*-

import ast
import astunparse
import os
from contextlib import redirect_stderr, redirect_stdout
from typing import List

from mas_framework.tools.coding.executor_utils import function_with_timeout
from mas_framework.tools.coding.executor_types import ExecuteResult, Executor


def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left # type: ignore
    except:
        call_str = ast_parsed.body[0].test # type: ignore

    return astunparse.unparse(call_str).strip()


def _execution_namespace():
    return {"__name__": "__arg_executor__"}


def _exec_code(code: str):
    namespace = _execution_namespace()
    exec(code, namespace)
    return None


def _exec_and_eval(func: str, assert_statement: str):
    namespace = _execution_namespace()
    exec(f"from typing import *\n{func}", namespace)
    func_call = get_call_str(assert_statement)
    return eval(func_call, namespace)


def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    try:
        output = function_with_timeout(_exec_and_eval, (func, assert_statement), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)


def _exec_code_get_answer(code: str):
    local_vars = {}
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        exec(code, {}, local_vars)
    if 'answer' in local_vars:
        return local_vars['answer']
    else:
        return None


def execute_code_get_return(code: str, timeout: int = 10):
    try:
        return function_with_timeout(_exec_code_get_answer, (code,), timeout)
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return f"Error occurred: {e}"

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        # Combine function code and assert statement
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        # Run the tests and collect the results
        success_tests = []
        failed_tests = []
        is_passing = True
        num_tests = len(func_test_list)
        for i in range(num_tests):
            try:
                function_with_timeout(_exec_code, (func_test_list[i],), timeout)
                success_tests.append(tests[i])
            except Exception:
                output = get_output(func, tests[i], timeout=timeout)
                failed_tests.append(f"{tests[i]} # output: {output}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """
        
        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(_exec_code, (code,), timeout)
            return True
        except Exception:
            return False
        
