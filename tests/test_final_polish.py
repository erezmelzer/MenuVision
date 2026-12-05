import pytest
from grounding import (parse_choices, reference_decision, spice_hint,
                       conflicting_spice, protein_allowed, dietary_match)

def test_json():
    assert parse_choices('{"choices":[0,2,5]}',3)==['0','2','5']

@pytest.mark.parametrize('raw',['{"choices":[true]}','{"choices":[6]}','{"choices":[]}','[1]','{"choices":["1"]}'])
def test_bad_json(raw):
    with pytest.raises(ValueError):
        parse_choices(raw,1)

def test_exact():
    assert reference_decision('Crème Brûlée',[{'name':'Creme Brulee','description':'custard','score':.8}])=='1'

def test_weak():
    assert reference_decision('Tuna',[{'name':'Lamb','description':'meat','score':.8}])=='0'

def test_spice():
    assert spice_hint('Seoul 🌶🌶🌶')=='hot'
    assert spice_hint('Nashville 🌶🌶🌶🌶')=='very hot'
    assert spice_hint('Salmon')=='unknown'

def test_conflict():
    assert conflicting_spice([['hot'],['mild']])
    assert not conflicting_spice([['hot'],None])

def test_fish():
    assert protein_allowed('Salmon sashimi','fresh fish')
    assert not protein_allowed('Lobster Roll','fresh fish')
    assert not protein_allowed('Beef','fresh fish')

def test_plant():
    assert dietary_match('Vegetable noodles','vegan')
    assert not dietary_match('Chicken salad','vegan')
    assert not dietary_match('Cheese fries','vegan')
    assert not dietary_match('Vegan cheese and butter','vegan')
