from chatbot.app import app


def test_valid_message():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"message": "Hello!"}
    )

    assert response.status_code == 200
    assert "answer" in response.get_json()


def test_empty_message():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"message": ""}
    )

    assert response.status_code == 400


def test_invalid_request():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"invalid": "data"}
    )

    assert response.status_code == 400


def test_non_json_request():
    client = app.test_client()

    response = client.post(
        "/predict",
        data="not json",
        content_type="text/plain"
    )

    assert response.status_code == 400
