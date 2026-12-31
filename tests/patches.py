from unittest import mock


class Patches:
    '''
    Changes attributes for one test only: each goes back to what it was
    when the test ends.
    '''

    def __init__(self, test):
        self.test = test

    def setattr(self, target, name, value):
        '''
        Gives target's attribute that value until the test ends.
        '''
        self.test.enterContext(mock.patch.object(target, name, value))
