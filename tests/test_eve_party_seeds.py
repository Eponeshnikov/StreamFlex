"""Eve's receiver draws its own random realisations; Bob's are untouched."""

from utils import PARTY_BOB, PARTY_EVE, cir_party, party_seed


def _cir(party):
    params = {} if party is None else {"party": party}
    return {"config_info": {"plugin_key": "cir_generator", "parameters": params}}


def _downstream(item):
    return {
        "config_info": {
            "plugin_key": "signal_channelizer",
            "parameters": {},
            "source_info": [{"config_info": {"plugin_key": "pulse_shaping"}}, item],
        }
    }


def test_party_is_read_through_the_lineage():
    assert cir_party(_downstream(_cir(PARTY_EVE))) == PARTY_EVE
    assert cir_party(_downstream(_cir(PARTY_BOB))) == PARTY_BOB
    assert cir_party(_downstream(_cir(None))) == PARTY_BOB


def test_bob_keeps_his_seed_and_eve_gets_a_different_stable_one():
    assert party_seed(7, PARTY_BOB) == 7
    assert party_seed(None, PARTY_EVE) is None
    eve = party_seed(7, PARTY_EVE)
    assert eve != 7
    assert eve == party_seed(7, PARTY_EVE)
    assert party_seed(8, PARTY_EVE) != eve
