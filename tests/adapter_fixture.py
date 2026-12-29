import time


class Example:
    name = "fixture"
    version = "1"

    def estimate(self, config, candidate):
        return candidate["bytes"]

    def execute(self, config, candidate, *, probe):
        mode = candidate.get("mode")
        if mode == "fail":
            raise MemoryError("simulated allocation failure")
        if mode == "sleep":
            time.sleep(3)
        if mode == "allocate":
            allocation = bytearray(100*1024**2)
            time.sleep(.12)
            return {"length": len(allocation)}
        if mode == "invalid":
            return [1,2,3]
        return {"updates": 2 if probe else config["updates"], "value": candidate.get("value", 1)}


def factory():
    return Example()


def other():
    return Example()
