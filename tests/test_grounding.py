import pytest
from grounding import *

def candidate(name, description='', score=.8):
    return {'name':name,'description':description,'score':score}

def test_numbered_order():
    assert parse_numbered(['2. b','1. a'],2)==['a','b']

@pytest.mark.parametrize('lines',[['1. a','1. b'],['1. a'],['a','b']])
def test_bad_numbering(lines):
    with pytest.raises(ValueError):
        parse_numbered(lines,2)

@pytest.mark.parametrize('name,ref', [('Grouper Truffle Roll','Lamb pastry rolls'),('Yellowtail Ceviche','Fried vegetables'),('Vegetarian Roll','Chicken spring rolls'),('Skinny Tuna Roll (No Rice)','Tuna sushi rice')])
def test_conflicts(name,ref):
    assert select_candidate(name,[candidate(ref)],'1') is None

def test_abstention():
    assert select_candidate('Salmon',[candidate('Salmon')],'0') is None

def test_valid_reference():
    assert select_candidate('Salmon',[candidate('Salmon')],'1') is not None

def test_dessert_preserved():
    assert course_category({'name':'Crème Brûlée'},'other',lambda _:False)=='dessert'

def test_course_gate():
    assert course_allowed(True,True)
    assert not course_allowed(False,True)
    assert not course_allowed(True,False)

def test_dietary_hints():
    assert dietary_hints('Yellowtail Ceviche')==''
    assert dietary_hints('Vegan Roll')=='vegan|vegetarian'
    assert dietary_hints('Vegetable Noodles')==''
    assert dietary_hints('Vegan Chicken')==''

def test_explanation_no_recipe():
    assert 'unknown' in explanation_text('Grouper Roll','',False,'dessert')
