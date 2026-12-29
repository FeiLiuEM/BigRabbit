from bigrabbit.safety import Probe, Slice


class Channel(Probe):
    def __init__(self, weights, hidden_size):
        self.channel = int(weights["channel"].item())
        if not 0 <= self.channel < hidden_size:
            raise ValueError("Channel outside hidden width")

    def on_slice(self, s: Slice, state):
        return s.tensor[0, self.channel].item()
