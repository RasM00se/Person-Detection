#import mlflow
class MockMLFlow:
    def set_experiment(*args):
        return
    def start_run(self):
        class MockRun:
            def __enter__(self):
                return self

            def __exit__(self):
                return
            
            class MockInfo:
                run_name='foo-mock'
            info = MockInfo()
        return MockRun()
    def log_metric(self, *args, **kwargs):
        return

mlflow = MockMLFlow()