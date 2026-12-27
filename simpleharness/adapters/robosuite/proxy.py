"""Methods shared by the two benchmark-side robot proxies."""
class Robot:
    def __init__(self, call):
        self._call=call

    def state(self):
        return self._call('state',(),{})

    def measure(self, camera, row, col, *, z=None, pair=None):
        return self._call('measure',(camera,row,col,z,pair),{})

    def camera(self,name):
        return self._call('camera',(name,),{})

    def project(self,camera,xyz):
        return self._call('project',(camera,xyz),{})

    def move(self, arm, xyz=None, rotvec=None):
        return self._call('move',(arm,xyz,rotvec),{})

    def sync(self, targets, grips=None):
        return self._call('sync',(targets,grips or {}),{})

    def gripper(self, arm, command):
        return self._call('gripper',(arm,command),{})

    def wait(self, steps=1):
        return self._call('wait',(steps,),{})

    def look(self):
        return self._call('look',(),{})
