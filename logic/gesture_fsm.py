class GestureFSM:
    def __init__(self):
        self.pinch_active = False

    def update(self, hand):
        if hand["pinch"] and not self.pinch_active:
            self.pinch_active = True
            return "grab_start"

        if not hand["pinch"] and self.pinch_active:
            self.pinch_active = False
            return "grab_end"

        if self.pinch_active:
            return "drag"

        return None
