# ADAMAS

Here is the public repository for our paper, "ADAMAS: Adaptive Domain-Aware Performance Anomaly Detection in Cloud Service Systems," which was accepted by ICSE 2025, Research Track. In this paper, we propose an adaptive and domain knowledge-aware approach to detecting performance anomalies in different services.


## Run

Python 3.12 is needed. 
```bash
pip install -r requirements.txt
```

Run 
```bash 
python test_adamas_falcon.py --optimize --trials 10
python test_adamas_flask.py --optimize --trials 10
python test_adamas_live.py --optimize --trials 10
```
