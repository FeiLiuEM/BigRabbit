from bigrabbit.readouts import LogitsReadout


ERRORS = {exc.__name__: exc for exc in (RuntimeError, TypeError, ValueError)}


class Faults(LogitsReadout):
    stage: str = ""
    exception: str = ""

    def arguments(self, count, vocab_size):
        if self.stage == "arguments":
            raise ERRORS[self.exception]("arguments failed")
        failure = self.exception if self.stage == "result" else ""
        return [{"row": i, "failure": failure} for i in range(count)]

    @staticmethod
    def compute(logits, *, row, failure):
        return logits[:1].float()

    @staticmethod
    def result(values, /, *, row, failure):
        if failure:
            raise ERRORS[failure]("result failed")
        return {"index": 42, "row": row}
