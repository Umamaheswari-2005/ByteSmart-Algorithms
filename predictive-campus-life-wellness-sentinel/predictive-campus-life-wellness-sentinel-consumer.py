import os
import json
import time
import pika

HOST = os.getenv("RABBITMQ_HOST", "rabbitmq")
PORT = int(os.getenv("RABBITMQ_PORT", "5672"))
VHOST = os.getenv("RABBITMQ_VHOST", "/")
USER = os.getenv("RABBITMQ_USERNAME", "guest")
PASSWORD = os.getenv("RABBITMQ_PASSWORD", "guest")
QUEUE = os.getenv("RABBITMQ_QUEUE", "student_wellness_predictions")


def callback(ch, method, properties, body):
    try:
        msg = json.loads(body)
        print("MESSAGE RECEIVED:", json.dumps(msg, indent=2), flush=True)
        ch.basic_ack(delivery_tag=method.delivery_tag)
    except Exception as e:
        print("Consumer error:", e, flush=True)
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)


def main():
    while True:
        try:
            conn = pika.BlockingConnection(pika.ConnectionParameters(
                host=HOST, port=PORT, virtual_host=VHOST,
                credentials=pika.PlainCredentials(USER, PASSWORD), heartbeat=60))
            ch = conn.channel()
            ch.queue_declare(queue=QUEUE, durable=True)
            ch.basic_qos(prefetch_count=1)
            ch.basic_consume(queue=QUEUE, on_message_callback=callback)
            print("Consumer waiting for messages...", flush=True)
            ch.start_consuming()
        except Exception as e:
            print("Connection lost, retrying in 5s:", e, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
