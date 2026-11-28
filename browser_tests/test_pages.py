import os
import pytest
from playwright.sync_api import expect

BASE=os.environ.get('PHISHGUARD_TEST_URL','http://127.0.0.1:8501')
@pytest.mark.parametrize('path,heading',[('/','Email Scanner'),('/url','URL Scanner'),('/performance','Model Performance'),('/lab','Adversarial Lab'),('/intelligence','Threat Intelligence'),('/guide','User Guide'),('/overview','About PhishGuard')])
def test_page(page,path,heading):
    page.goto(BASE+path)
    expect(page.get_by_role('heading',name=heading,exact=True)).to_be_visible(timeout=60000)
    expect(page.get_by_test_id('stException')).to_have_count(0)
def test_email_scan(page):
    page.goto(BASE+'/')
    page.get_by_role('textbox',name='Email content').fill('Subject: Course meeting\n\nThe lecture starts at noon.')
    page.get_by_role('button',name='Analyze Email',exact=True).click(timeout=60000)
    expect(page.get_by_role('heading',name='Analysis Result')).to_be_visible(timeout=60000)
    expect(page.get_by_test_id('stException')).to_have_count(0)
    expect(page.get_by_text('Analysis failed:',exact=False)).to_have_count(0)
def test_url_scan(page):
    page.goto(BASE+'/url')
    page.get_by_role('textbox',name='Website address').fill('https://example.org/')
    page.get_by_role('button',name='Analyze URL',exact=True).click(timeout=60000)
    expect(page.get_by_role('heading',name='Analysis Result')).to_be_visible(timeout=60000)
    expect(page.get_by_text('Analysis failed:',exact=False)).to_have_count(0)
def test_mobile_navigation(page):
    page.set_viewport_size({'width':390,'height':844})
    page.goto(BASE+'/')
    expect(page.get_by_role('link',name='User Guide',exact=True)).to_be_visible(timeout=60000)
    page.get_by_role('link',name='User Guide',exact=True).click()
    expect(page.get_by_role('heading',name='User Guide',exact=True)).to_be_visible(timeout=60000)
