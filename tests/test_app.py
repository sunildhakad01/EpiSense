from streamlit.testing.v1 import AppTest


def test_app_runs_for_every_district():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    for name in app.selectbox[0].options:
        app.selectbox[0].set_value(name).run()
        assert not app.exception, name
        assert len(app.metric) == 3
