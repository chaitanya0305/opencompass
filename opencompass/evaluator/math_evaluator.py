# flake8: noqa

import atexit
import multiprocessing
import os

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS


def _verify_worker(pred, ref):
    """Run parse + verify inside the worker process and return the result."""
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import (ExprExtractionConfig, LatexExtractionConfig,
                                 parse, verify)

        j_with_env = f'${ref}$'
        gold_parsed = parse(
            j_with_env,
            extraction_mode='first_match',
            extraction_config=[
                LatexExtractionConfig(),
                ExprExtractionConfig(),
            ],
        )

        if len(gold_parsed) == 0:
            return ('empty', )

        answer_parsed = parse(
            pred,
            extraction_config=[
                LatexExtractionConfig(
                    normalization_config=NormalizationConfig(
                        nits=False,
                        malformed_operators=False,
                        basic_latex=True,
                        equations=True,
                        boxed='all',
                        units=True,
                    ),
                    boxed_match_priority=0,
                    try_extract_without_anchor=False,
                )
            ],
            extraction_mode='first_match',
        )

        answer_correct = float(verify(answer_parsed, gold_parsed))
        return ('ok', answer_correct, str(answer_parsed), str(gold_parsed))
    except Exception as e:
        return ('error', str(e))


def _warm_up_worker():
    """Load math_verify and sympy once so that worker startup is not billed
    to the first sample's timeout."""
    _verify_worker('1', '1')
    return os.getpid()


# Seconds allowed for the worker to start. With the ``spawn`` (macOS,
# Windows) and ``forkserver`` (Linux, Python >= 3.14) start methods the
# worker re-imports the parent's ``__main__`` and ``opencompass``, which can
# take far longer than the per-sample timeout.
_WORKER_STARTUP_TIMEOUT = 600
_pool = None


def _shutdown_pool():
    global _pool
    if _pool is not None:
        _pool.terminate()
        _pool.join()
        _pool = None


atexit.register(_shutdown_pool)


def _get_pool():
    """Return a single-process pool that is reused across samples.

    The per-sample timeout must only cover parse + verify. Starting a fresh
    process per sample billed interpreter startup and imports to the sample,
    so every sample timed out under ``spawn``/``forkserver``.
    """
    global _pool
    if _pool is None:
        pool = multiprocessing.Pool(processes=1)
        try:
            pool.apply_async(_warm_up_worker).get(_WORKER_STARTUP_TIMEOUT)
        except BaseException:
            pool.terminate()
            pool.join()
            raise
        _pool = pool
    return _pool


def _verify_with_timeout(pred, ref, timeout=10):
    """Run ``_verify_worker`` in the worker process with a per-sample
    timeout.

    A sample that exceeds the timeout kills the worker; the next sample
    starts a new one.
    """
    try:
        async_result = _get_pool().apply_async(_verify_worker, (pred, ref))
    except Exception as e:
        return {'error': True, 'msg': str(e)}

    try:
        result = async_result.get(timeout)
    except multiprocessing.TimeoutError:
        _shutdown_pool()
        return {'timed_out': True}
    except Exception as e:
        _shutdown_pool()
        return {'error': True, 'msg': str(e)}

    if result[0] == 'empty':
        return {'skipped': True}
    elif result[0] == 'error':
        return {'error': True, 'msg': result[1]}
    else:
        return {
            'answer_correct': result[1],
            'answer_parsed': result[2],
            'gold_parsed': result[3],
        }


@ICL_EVALUATORS.register_module()
class MATHVerifyEvaluator(BaseEvaluator):

    def _score_single_prediction(self, prediction, reference):
        result = _verify_with_timeout(prediction, reference, timeout=10)

        if result.get('timed_out') or result.get('error'):
            detail = {
                'pred':
                prediction if result.get('timed_out') else result.get(
                    'msg', ''),
                'answer':
                reference,
                'correct':
                False,
            }
            return 0.0, detail

        if result.get('skipped'):
            return 0.0, {
                'pred': prediction,
                'answer': reference,
                'correct': False,
                'skipped': True,
            }

        answer_correct = result['answer_correct']
        detail = {
            'pred': result['answer_parsed'],
            'answer': result['gold_parsed'],
            'correct': True if answer_correct else False,
        }
        return answer_correct, detail

    def score(self, predictions, references, test_set=None):
        try:
            from latex2sympy2_extended import NormalizationConfig
            from math_verify import (ExprExtractionConfig,
                                     LatexExtractionConfig, parse, verify)
        except ImportError:
            raise ImportError('Failed to import required modules. Please '
                              'install the necessary packages: '
                              'pip install math_verify latex2sympy2_extended')

        self.is_num_equal(predictions, references)

        correct = 0
        count = 0
        details = []
        for i, j in zip(predictions, references):
            count += 1
            if isinstance(i, (list, tuple)):
                candidate_scores = []
                candidate_details = []
                for prediction in i:
                    score, detail = self._score_single_prediction(
                        prediction, j)
                    candidate_scores.append(score)
                    if detail is not None:
                        candidate_details.append(detail)

                answer_correct = (sum(candidate_scores) / len(candidate_scores)
                                  if candidate_scores else 0.0)
                correct += answer_correct
                details.append({
                    'pred': [detail['pred'] for detail in candidate_details],
                    'answer':
                    candidate_details[0]['answer'] if candidate_details else j,
                    'correct':
                    answer_correct == 1.0,
                    'pass_at_1':
                    answer_correct,
                    'candidate_details':
                    candidate_details,
                })
                continue

            answer_correct, detail = self._score_single_prediction(i, j)
            if detail is None:
                continue

            correct += answer_correct
            details.append(detail)
        result = {'accuracy': 100 * correct / count, 'details': details}
        return result


if __name__ == '__main__':
    import sympy
    from math_verify import parse
    test_cases = [
        # 1. Basic arithmetic operations
        r'Simple fraction: \boxed{\frac{1}{2}}',
        r'Addition: \boxed{2 + 3}',
        r'Multiplication: \boxed{2 \times 3}',
        # 2. Algebraic expressions
        r'Quadratic: \boxed{x^2 + 2x + 1}',
        r'Polynomial: \boxed{3x^3 - 2x^2 + 4x - 5}',
        # 3. Trigonometric functions
        r'Trigonometry: \boxed{\sin(x) + \cos(x)}',
        r'Complex trig: \boxed{\tan^2(x) + \sec^2(x)}',
        # 4. Roots and exponents
        r'Square root: \boxed{\sqrt{16}}',
        r'Complex root: \boxed{\sqrt[3]{x^2 + 1}}',
        # 5. Logarithms
        r'Natural log: \boxed{\ln(e^2)}',
        r'Log base: \boxed{\log_2(8)}',
        # 6. Limits and summations
        r'Limit: \boxed{\lim_{x \to 0} \frac{\sin(x)}{x}}',
        r'Sum: \boxed{\sum_{i=1}^{n} i}',
        # 7. Integrals
        r'Integral: \boxed{\int_{0}^{1} x^2 dx}',
        r'Double integral: \boxed{\int_{0}^{1}\int_{0}^{1} xy \,dx\,dy}',
        # 8. Matrices
        r'Matrix: \boxed{\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}}',
        # 9. Complex combinations
        r'Complex expr: \boxed{\frac{\sqrt{x^2 + 1}}{\ln(x)} + '
        r'\int_{0}^{x} t^2 dt}',
        # 10. Error cases
        r'Empty: \boxed{}',
        r'Invalid: \boxed{\frac{1}}',  # Missing denominator
        r'Nested: \boxed{\boxed{1}}',  # Nested boxed
    ]

    def print_result(expr: str, result: list):
        print('\n' + '=' * 50)
        print(f'Input: {expr}')
        print(f'Output type: {type(result)}')
        print(f'Output: {result}')

        # If result is sympy expression, show more information
        if result:
            for item in result:
                if isinstance(item, sympy.Basic):
                    print(f'Sympy repr: {repr(item)}')
                    try:
                        print(f'Evaluated: {item.evalf()}')
                    except Exception as e:
                        print(f'Cannot evaluate: {e}')

    # Test all cases
    for test_expr in test_cases:
        try:
            result = parse(test_expr)
            print_result(test_expr, result)
        except Exception as e:
            print(f'\nError processing {test_expr}: {e}')

    # Special test: verify numerical calculations
    numerical_tests = [
        r'\boxed{2 + 2}',  # Should equal 4
        r'\boxed{\frac{1}{2} + \frac{1}{3}}',  # Should equal 5/6
        r'\boxed{\sqrt{16} + \sqrt{9}}',  # Should equal 7
    ]

    print('\n' + '=' * 50 + '\nNumerical Verification Tests:')
    for test_expr in numerical_tests:
        try:
            result = parse(test_expr)
            if result and isinstance(result[0], sympy.Basic):
                expr = result[0]
                print(f'\nExpression: {test_expr}')
                print(f'Symbolic: {expr}')
                print(f'Numerical value: {float(expr.evalf())}')
        except Exception as e:
            print(f'\nError in numerical test {test_expr}: {e}')
