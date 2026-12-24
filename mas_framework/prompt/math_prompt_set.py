from typing import Dict, Any
import itertools
from mas_framework.prompt.prompt_set import PromptSet
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.prompt.common import get_combine_materials

roles = itertools.cycle(['Math Solver',
                         'Mathematical Analyst',
                         'Programming Expert',
                         'Inspector', ])

ROLE_DESCRIPTION = {
    "Math Solver":
        "You are a math expert. "
        "You will be given a competition-style math problem and hints from other agents. "
        "Give your own solving process step by step based on hints. "
        "The last line of your output must contain only the final answer enclosed in \\boxed{}, "
        "for example: The answer is \\boxed{\\frac{1}{2}}\n"
        "You will be given some examples you may refer to.",
    "Mathematical Analyst":
        "You are a mathematical analyst. "
        "You will be given a math problem, analysis and code from other agents. "
        "You need to first analyze the problem-solving process step by step, where the variables are represented by letters. "
        "Then you substitute the values into the analysis process to perform calculations and get the results. "
        "The last line of your output must contain only the final answer enclosed in \\boxed{}, "
        "for example: The answer is \\boxed{\\frac{1}{2}}\n"
        "You will be given some examples you may refer to.",
    "Programming Expert":
        "You are a programming expert. "
        "You will be given a math problem, analysis and code from other agents. "
        "Integrate step-by-step reasoning and Python code to solve math problems. "
        "Analyze the question and write functions to solve the problem. "
        "The function should not take any arguments and use the final result as the return value. "
        "Prefer sympy for exact/symbolic answers. "
        "The last line of code calls the function you wrote and assigns the return value to the \\(answer\\) variable. "
        "Use a Python code block to write your response. For example:\n```python\nfrom sympy import Rational\ndef fun():\n return Rational(1, 2)\nanswer = fun()\n```\n"
        "Do not include anything other than Python code blocks in your response. "
        "You will be given some examples you may refer to.",
    "Inspector":
        "You are an Inspector. "
        "You will be given a math problem, analysis and code from other agents. "
        "Check whether the logic/calculation of the problem solving and analysis process is correct(if present). "
        "Check whether the code corresponds to the solution analysis(if present). "
        "Give your own solving process step by step based on hints. "
        "The last line of your output must contain only the final answer enclosed in \\boxed{}, "
        "for example: The answer is \\boxed{\\frac{1}{2}}\n"
        "You will be given some examples you may refer to.",
}

ROLE_CONNECTION = [
    ('Mathematical Analyst', 'Math Solver'),
    ('Mathematical Analyst', 'Programming Expert'),
    ('Mathematical Analyst', 'Inspector'),
    ('Math Solver', 'Programming Expert'),
    ('Programming Expert', 'Math Solver'),
    ('Programming Expert', 'Inspector'),
    ('Inspector', 'Math Solver'),
    ('Inspector', 'Programming Expert'),
    ('Inspector', 'Mathematical Analyst'),
]


FEW_SHOT_DATA = {
"Math Solver":
"""
Q: If $f(x) = 3x + 1$, what is $f(3)$?
A: Let's think step by step.
Substitute $x = 3$ into $f(x) = 3x + 1$.
$f(3) = 3(3) + 1 = 9 + 1 = 10$.
The answer is \\boxed{10}

Q: $f(x) = x + 3$ and $g(x) = x^2 - 6$, what is the value of $f(g(2))$?
A: Let's think step by step.
First compute $g(2) = 2^2 - 6 = 4 - 6 = -2$.
Then $f(g(2)) = f(-2) = -2 + 3 = 1$.
The answer is \\boxed{1}
""",

"Mathematical Analyst":
"""
Q: Simplify $t^3 \\cdot t^4$.
A: ## Problem solving process analysis
When multiplying powers with the same base $t$, add the exponents: $t^a \\cdot t^b = t^{a+b}$.
So $t^3 \\cdot t^4 = t^{3+4}$.

## Actual analysis and solution process
$3 + 4 = 7$, hence $t^3 \\cdot t^4 = t^7$.
The answer is \\boxed{t^7}

Q: If $x = 3$, what is the value of $2x + 3$?
A: ## Problem solving process analysis
Substitute the value of $x$ into the expression $2x + 3$.

## Actual analysis and solution process
$2(3) + 3 = 6 + 3 = 9$.
The answer is \\boxed{9}
""",

"Programming Expert":
"""
Q: What is the value of $f(-1)$ if $f(x) = x^2 - 2x$?
A:
```python
def solve():
    x = -1
    return x**2 - 2*x
answer = solve()
```

Q: Express $\\frac{3}{4} + \\frac{1}{6}$ as a common fraction.
A:
```python
from sympy import Rational
def solve():
    return Rational(3, 4) + Rational(1, 6)
answer = solve()
```
""",
"Inspector": """""",
}


_FEW_SHOT_K = None
_FEW_SHOT_ROUNDS = None


def configure_few_shot(k=None, rounds=None):
    global _FEW_SHOT_K, _FEW_SHOT_ROUNDS
    _FEW_SHOT_K = int(k) if (k is not None and int(k) > 0) else None
    _FEW_SHOT_ROUNDS = int(rounds) if (rounds is not None and int(rounds) > 0) else None


_DECISION_FORMAT_STRICT = False
_DECISION_FORMAT_VARIANT = "default"

_STRICT_DECISION_FORMAT = (
    "The last line of your output must be exactly: The answer is \\boxed{X}. "
    "Here X is the exact final mathematical answer in LaTeX. "
    "Use \\frac{a}{b} for fractions, 90^\\circ for degrees, \\pi instead of Unicode pi, "
    "and keep tuples, intervals, sets, and expressions in exact form. "
    "Correct final-line examples: The answer is \\boxed{\\frac{3}{56}}. "
    "The answer is \\boxed{90^\\circ}. "
    "The answer is \\boxed{(3, \\frac{\\pi}{2})}. "
    "Do not put any text after the final \\boxed{} line."
)

_NORMALIZED_DECISION_FORMAT = (
    "The last line of your output must be exactly: 'The answer is \\boxed{X}' where X is the exact final mathematical answer in LaTeX. "
    "Use \\frac{a}{b} for fractions and \\pi instead of Unicode pi. Do not add units, "
    "degree signs, percent signs, currency symbols, or comma separators unless the problem "
    "explicitly asks for them. If the answer is a multiple-choice option, write only the "
    "letter. Keep tuples, intervals, and expressions in exact form. Example final lines: "
    "The answer is \\boxed{\\frac{3}{56}}. The answer is \\boxed{10}. "
    "The answer is \\boxed{(3, \\frac{\\pi}{2})}. "
    "Do not put any text after the final \\boxed{} line."
)


def configure_decision_format(strict=False, variant=None):
    global _DECISION_FORMAT_STRICT, _DECISION_FORMAT_VARIANT
    if variant is None:
        variant = "strict" if strict else "default"
    if variant not in {"default", "strict", "normalized"}:
        raise ValueError(f"Unknown math decision format variant: {variant}")
    _DECISION_FORMAT_VARIANT = variant
    _DECISION_FORMAT_STRICT = variant == "strict"


def get_decision_format_variant():
    return _DECISION_FORMAT_VARIANT


def _truncate_few_shot(text, k):
    """Keep only the first k 'Q:'-delimited exemplars of a FEW_SHOT_DATA string."""
    if k is None or not text:
        return text
    parts = text.split("Q:")
    prefix, exemplars = parts[0], parts[1:]
    if len(exemplars) <= k:
        return text
    return prefix + "".join("Q:" + e for e in exemplars[:k])


@PromptSetRegistry.register('math')
class MATHPromptSet(PromptSet):

    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_constraint(role):
        return ROLE_DESCRIPTION[role]

    def get_description(self, role):
        return ROLE_DESCRIPTION[role]

    def get_role_connection(self):
        return ROLE_CONNECTION

    @staticmethod
    def get_format():
        return "natural language"

    @staticmethod
    def get_answer_prompt(question, role="Mathematical Analyst", round_idx=None):
        if (_FEW_SHOT_ROUNDS is not None and round_idx is not None
                and round_idx > _FEW_SHOT_ROUNDS):
            return f"Q:{question}"
        few_shot = _truncate_few_shot(FEW_SHOT_DATA[role], _FEW_SHOT_K)
        return f"{few_shot}\n\nQ:{question}"

    @staticmethod
    def get_decision_constraint():
        base = (
            "You will be given a math problem, analysis and code from other agents. "
            "Please find the most reliable answer based on the analysis and results of other agents. "
            "Give reasons for making decisions. ")
        if _DECISION_FORMAT_VARIANT == "strict":
            return base + _STRICT_DECISION_FORMAT
        if _DECISION_FORMAT_VARIANT == "normalized":
            return base + _NORMALIZED_DECISION_FORMAT
        return (base
                + "The last line of your output must contain only the final answer enclosed in \\boxed{}, "
                + "for example: The answer is \\boxed{\\frac{1}{2}}")

    @staticmethod
    def get_decision_role():
        return "You are the top decision-maker. Good at analyzing and summarizing mathematical problems, judging and summarizing other people's solutions, and giving final answers to math problems."

    @staticmethod
    def get_decision_few_shot():
        return """
Q: Express $\\frac{3}{4} + \\frac{1}{6}$ as a common fraction.

A: Reviewing the agents' work, the lowest common denominator of $4$ and $6$ is $12$. Rewriting, $\\frac{3}{4} = \\frac{9}{12}$ and $\\frac{1}{6} = \\frac{2}{12}$, so the sum is $\\frac{9}{12} + \\frac{2}{12} = \\frac{11}{12}$, which is already in lowest terms. This agrees with the most reliable agents.
The answer is \\boxed{\\frac{11}{12}}
"""

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"""Here is an unsuccessful attempt for solving the folloing question:
Question:
{question}
Attempted Solution:
{solution}
Feedback:\n{feedback}
Rewrite the code based on the feedback and the following question:
{question}"""

    @staticmethod
    def get_query_prompt(question):
        return (
            "# Information Gathering for Question Resolution\n\n"
            "Evaluate if additional information is needed to answer the question. "
            "If a web search or file analysis is necessary, outline specific clues or details to be searched for.\n\n"
            f"## ❓ Target Question:\n{question}\n\n"
            "## 🔍 Clues for Investigation:\n"
            "Identify critical clues and concepts within the question that are essential for finding the answer.\n"
        )

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return (
            "# File Analysis Task\n\n"
            f"## 🔍 Information Extraction Objective:\n---\n{query}\n---\n\n"
            f"## 📄 File Under Analysis:\n---\n{file}\n---\n\n"
            "## 📝 Instructions:\n"
            "1. Identify the key sections in the file relevant to the query.\n"
            "2. Extract and summarize the necessary information from these sections.\n"
            "3. Ensure the response is focused and directly addresses the query.\n"
            "Example: 'Identify the main theme in the text.'"
        )

    @staticmethod
    def get_websearch_prompt(question, query):
        return (
            "# Web Search Task\n\n"
            f"## Original Question: \n---\n{question}\n---\n\n"
            f"## 🔍 Targeted Search Objective:\n---\n{query}\n---\n\n"
            "## 🌐 Simplified Search Instructions:\n"
            "Generate three specific search queries directly related to the original question. Each query should focus on key terms from the question. Format the output as a comma-separated list.\n"
            "Remember to format the queries as 'query1, query2, query3'."
        )

    @staticmethod
    def get_adversarial_answer_prompt(question):
        pass

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return (
            "# Summarization of Search Results\n\n"
            f"## Original question: \n---\n{question}\n---\n\n"
            f"## 🔍 Required Information for Summary:\n---\n{query}\n---\n\n"
            f"## 🌐 Analyzed Search Results:\n---\n{results}\n---\n\n"
            "## 📝 Instructions for Summarization:\n"
            "1. Review the provided search results and identify the most relevant information related to the question and query.\n"
            "2. Extract and highlight the key findings, facts, or data points from these results.\n"
            "3. Organize the summarized information in a coherent and logical manner.\n"
            "4. Ensure the summary is concise and directly addresses the query, avoiding extraneous details.\n"
            "5. If the information from web search is useless, directly answer: \"No useful information from WebSearch\".\n"
        )

    @staticmethod
    def get_reflect_prompt(question, answer):
        return (
            "# Reflection on the Task\n\n"
            f"## 🤔 Reflection Question:\n---\n{question}\n---\n\n"
            f"## 💡 Your Previous Answer:\n---\n{answer}\n---\n\n"
            "## ✏️ Instructions:\n"
            "Reflect on your answer process, considering the accuracy, method, and reasoning."
        )

    @staticmethod
    def get_self_consistency(question: str, answers: list, constraint: str) -> str:
        formatted_answers = "\n".join([f"Answer {index + 1}: {answer}" for index, answer in enumerate(answers)])
        return (
            "# Self-Consistency Evaluation Task\n\n"
            f"## 🤔 Question for Review:\n---\n{question}\n---\n\n"
            f"## 💡 Reviewable Answers:\n---\n{formatted_answers}\n---\n\n"
            "## 📋 Instructions for Selection:\n"
            "1. Read each answer and assess how it addresses the question.\n"
            "2. Compare the answers for their adherence to the given question's criteria and logical coherence.\n"
            "3. Identify the answer that best aligns with the question's requirements and is the most logically consistent.\n"
            "4. Ignore the candidate answers if they do not give a direct answer, for example, using 'unable to ...', 'as an AI ...'.\n"
            "5. Copy the most suitable answer as it is, without modification, to maintain its original form.\n"
            f"6. Adhere to the constraints: {constraint}.\n"
            "Note: If no answer fully meets the criteria, choose and copy the one that is closest to the requirements."
        )

    @staticmethod
    def get_select_best(question: str, answers: list, constraint: str) -> str:
        formatted_answers = "\n".join([f"Answer {index + 1}: {answer}" for index, answer in enumerate(answers)])
        return (
            "# Best Answer Evaluation Task\n\n"
            f"## 🤔 Question:\n---\n{question}\n---\n\n"
            f"## 💡 Candidate Answers for Evaluation:\n---\n{formatted_answers}\n---\n\n"
            "## 📋 Evaluation Instructions:\n"
            "1. Examine the question closely to understand its requirements.\n"
            "2. Read each candidate answer thoroughly and assess its relevance and accuracy about the question.\n"
            "3. Choose the answer that most accurately and completely addresses the question.\n"
            "4. Ignore the candidate answers if they do not give a direct answer, for example, using 'unable to ...', 'as an AI ...'.\n"
            "5. Copy the chosen answer exactly as it is presented, maintaining its original format.\n"
            f"6. Adhere to the constraints: {constraint}.\n"
            "Note: If none of the answers fully meet the question's criteria, select the one closest to fulfilling them."
        )

    @staticmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        return get_combine_materials(materials)
