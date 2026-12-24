import inferlab.generator as generator
from inferlab import models


def test_model_pin_lives_in_one_module():
    assert models.MODEL_ID and len(models.MODEL_REVISION) == 40
    assert generator.MODEL_ID is models.MODEL_ID  # imported, not retyped
