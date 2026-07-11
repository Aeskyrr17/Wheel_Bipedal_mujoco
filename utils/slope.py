class Slope:
    def __init__(self, default_val=0.0, path=0.0):
        self._val = float(default_val)
        self._increase_path = float(path)
        self._decrease_path = float(path)
        self._reached = False

    def set_default(self, val):
        self._val = float(val)

    def set_path(self, path):
        self._increase_path = float(path)
        self._decrease_path = float(path)

    def set_increase_path(self, path):
        self._increase_path = float(path)

    def set_decrease_path(self, path):
        self._decrease_path = float(path)

    def get_val(self):
        return self._val

    def update_val(self, new_val):
        new_val = float(new_val)
        delta = new_val - self._val

        if (
            (delta >= 0.0 and delta < self._increase_path)
            or (delta < 0.0 and delta > -self._decrease_path)
        ):
            self._val = new_val
            self._reached = True
        else:
            self._reached = False
            if new_val < self._val:
                self._val -= self._decrease_path
            else:
                self._val += self._increase_path

        return self._val

    def check_reached(self):
        return self._reached

    # C++ 风格别名，方便和参考代码逐行对照。
    SetDefault = set_default
    SetPath = set_path
    SetIncreasePath = set_increase_path
    SetDecreasePath = set_decrease_path
    GetVal = get_val
    UpdateVal = update_val
    CheckReached = check_reached


SLOPE = Slope