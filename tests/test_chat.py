from chatbot.chat import predict_class, get_response, get_chatbot_response


def test_predict_class():
    tag, probability = predict_class("Hello!")

    assert isinstance(tag, str)
    assert 0 <= probability <= 1


def test_get_response():
    response = get_response("greeting")

    assert isinstance(response, str)
    assert len(response) > 0


def test_get_chatbot_response():
    response = get_chatbot_response("Hello!")

    assert isinstance(response, dict)
    assert "answer" in response
    assert "action" in response
    assert isinstance(response["answer"], str)
    assert response["action"] is None