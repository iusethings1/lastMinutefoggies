"""Tests for simple game loops, deadline interruption and cached-game reuse."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from experiments.misty_tuning_runner import AllocationStop, Controller, collect, path_for


class LoopTests(unittest.TestCase):
    def fake(self,output,controller,slow=False):
        calls=[];lock=threading.Lock()
        def read(p):return json.loads(p.read_text())
        def save(p,value):p.write_text(json.dumps(value))
        def play(task):
            args,plan,c,o,p,s,m=task;path=path_for(args,plan,task)
            if path.exists():row=read(path)
            else:
                with lock:calls.append(path.name)
                if slow:
                    controller.stopped.wait(2)
                    raise AllocationStop()
                row=dict(candidate=c,opponent=o,pair=p,side=s,score=.5)
                save(path,row)
            return row,hashlib.sha256(path.read_bytes()).hexdigest(),path.name
        return SimpleNamespace(read=read,save=save,play=play,identity=lambda a:{},
             summarize=lambda rows:dict(games=len(rows),score=.5)),calls

    def test_loops_skip_cached_games_and_finish_stage(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td);(output/'manifest.json').write_text('{}')
            args=SimpleNamespace(output=output,workers=3)
            plan=dict(name='stage',index=0,candidates=['a','b'],opponents=['x'],pairs=2)
            directory=output/'stages/stage';directory.mkdir(parents=True)
            old=directory/'a-x-0000-black.json.gz';old.write_text(json.dumps(dict(candidate='a',opponent='x',pair=0,side='black',score=.5)))
            original=old.read_bytes();controller=Controller(30,0)
            campaign,calls=self.fake(output,controller)
            result=collect(campaign,controller,args,plan,'manifest',0)
            self.assertEqual(len(result['rows']),8);self.assertEqual(len(calls),7)
            self.assertEqual(len(set(calls)),7);self.assertEqual(old.read_bytes(),original)
            self.assertTrue((directory/'complete.json').exists())

    def test_deadline_pauses_without_scoring_unfinished_games(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td);(output/'manifest.json').write_text('{}')
            args=SimpleNamespace(output=output,workers=2)
            plan=dict(name='stage',index=0,candidates=['a'],opponents=['x'],pairs=2)
            controller=Controller(.05,0);campaign,calls=self.fake(output,controller,slow=True)
            controller.start()
            try:result=collect(campaign,controller,args,plan,'manifest',0)
            finally:controller.finish()
            self.assertIsNone(result)
            self.assertEqual(len(list(output.glob('stages/*/*.json.gz'))),0)
            status=json.loads((output/'status.json').read_text())
            self.assertTrue(status['paused_for_allocation']);self.assertEqual(status['saved_games'],0)
            # Next allocation fills exactly the missing games under the same plan.
            next_controller=Controller(30,0);next_campaign,next_calls=self.fake(output,next_controller)
            result=collect(next_campaign,next_controller,args,plan,'manifest',0)
            self.assertEqual(len(result['rows']),4);self.assertEqual(len(next_calls),4)

    def test_deadline_terminates_wire_processes_without_chess_loss(self):
        import referee
        from rl.game import Command,bot_factory
        script="import sys,time;sys.stdin.readline();sys.stdin.readline();print('ready',flush=True);time.sleep(30)"
        seen=[]
        def factory(*args):
            bot=bot_factory(*args);seen.append(bot);return bot
        controller=Controller(.5,0);controller.start()
        started=time.monotonic()
        try:
            with self.assertRaises(AllocationStop):
                controller.game_wrapper(referee,factory)(Command((sys.executable,'-u','-c',script)),
                    Command((sys.executable,'-u','-c',script)),base=180,increment=2,max_plies=8)
        finally:controller.finish()
        self.assertLess(time.monotonic()-started,8)
        self.assertTrue(seen);self.assertTrue(all(bot.proc.poll() is not None for bot in seen))

    def test_real_wire_failure_is_not_hidden_as_allocation_pause(self):
        import referee
        from rl.game import Command,bot_factory
        script="import sys;sys.stdin.readline();sys.stdin.readline();print('bad startup',flush=True)"
        controller=Controller(30,0)
        replay=controller.game_wrapper(referee,bot_factory)(Command((sys.executable,'-u','-c',script)),
            Command((sys.executable,'-u','-c',script)),base=180,increment=2,max_plies=8)
        self.assertIn('failedSide',replay);self.assertFalse(controller.stopped.is_set())


if __name__=='__main__':unittest.main()
