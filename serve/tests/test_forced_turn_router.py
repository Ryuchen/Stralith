import unittest
from collections import namedtuple

from serve.router import Router

Svc = namedtuple("Svc", ["model", "engine"])
Engine = namedtuple("Engine", ["batch"])


class ForcedTurnRouter(unittest.TestCase):
    def make_router(self, batch):
        engine = Engine(batch)
        svc = Svc("A", engine)
        router = Router([svc])
        router.active[svc] = None
        return router, svc

    def close_router(self, router):
        with router.cv:
            router.stopping = True
            router.cv.notify_all()
        if router.worker is not None:
            router.worker.join(timeout=2)

    def test_batch_capacity_belongs_to_the_whole_reply_between_passes(self):
        for slots in (1, 2):
            with self.subTest(slots=slots):
                router, svc = self.make_router(slots)
                try:
                    running = [router.join(svc, generation=True, forced=True) for _ in range(slots)]
                    waiting = router.join(svc, generation=True)
                    try:
                        for turn in running:
                            self.assertTrue(router.wait(turn, 5))
                        self.assertFalse(router.wait(waiting, 0))
                        self.assertEqual(len(router.queue), 1)
                        router.leave(running.pop())
                        self.assertTrue(router.wait(waiting, 5))
                    finally:
                        router.leave(waiting)
                        for turn in running:
                            router.leave(turn)
                finally:
                    self.close_router(router)

    def test_cancel_waiting_forced_call_restores_engine_admission(self):
        router, svc = self.make_router(1)
        try:
            first = router.join(svc, generation=True)
            forced = router.join(svc, generation=True, forced=True)
            last = router.join(svc, generation=True)
            try:
                self.assertTrue(router.wait(first, 5))
                self.assertFalse(router.wait(forced, 0))
                self.assertFalse(router.wait(last, 0))
                router.leave(forced)
                self.assertTrue(router.wait(last, 5))
            finally:
                router.leave(last)
                router.leave(forced)
                router.leave(first)
        finally:
            self.close_router(router)

    def test_ordinary_requests_without_forced_turns_still_enter_engine_admission(self):
        router, svc = self.make_router(1)
        try:
            first = router.join(svc, generation=True)
            second = router.join(svc, generation=True)
            self.assertTrue(router.wait(first, 1))
            self.assertTrue(router.wait(second, 1))
            router.leave(second)
            router.leave(first)
        finally:
            self.close_router(router)


if __name__ == "__main__":
    unittest.main()
