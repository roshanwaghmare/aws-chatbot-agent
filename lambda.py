import json
import boto3

bedrock = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1"
)

def lambda_handler(event, context):

    try:
        print("EVENT:", json.dumps(event))

        # Handle API Gateway, Lambda URL, and direct invocation
        if "body" in event:
            body = event["body"]

            if isinstance(body, str):
                body = json.loads(body)
        else:
            body = event

        user_message = body.get("message", "")
        history = body.get("history", [])

        if not user_message:
            return {
                "statusCode": 400,
                "headers": {
                    "Content-Type": "application/json",
                    "Access-Control-Allow-Origin": "*"
                },
                "body": json.dumps({
                    "error": "message field is required"
                })
            }

        # Build conversation history
        messages = []

        for item in history:

            if item.get("user"):
                messages.append({
                    "role": "user",
                    "content": [
                        {
                            "text": item["user"]
                        }
                    ]
                })

            if item.get("assistant"):
                messages.append({
                    "role": "assistant",
                    "content": [
                        {
                            "text": item["assistant"]
                        }
                    ]
                })

        # Current user message
        messages.append({
            "role": "user",
            "content": [
                {
                    "text": user_message
                }
            ]
        })

        request_body = {
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": 500,
                "temperature": 0.7,
                "topP": 0.9
            }
        }

        response = bedrock.invoke_model(
            modelId="amazon.nova-lite-v1:0",
            body=json.dumps(request_body),
            contentType="application/json",
            accept="application/json"
        )

        result = json.loads(response["body"].read())

        print("BEDROCK_RESPONSE:", json.dumps(result))

        reply = result["output"]["message"]["content"][0]["text"]

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
                "Access-Control-Allow-Methods": "OPTIONS,POST,GET"
            },
            "body": json.dumps({
                "response": reply
            })
        }

    except Exception as e:

        print("ERROR:", str(e))

        return {
            "statusCode": 500,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*"
            },
            "body": json.dumps({
                "error": str(e)
            })
        }
