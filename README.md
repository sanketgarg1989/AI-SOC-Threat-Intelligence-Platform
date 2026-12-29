# AI-SOC Threat Intelligence Platform
**A Multi-Modal Machine Learning and Deep Learning Framework for Automated Cyber Threat Detection and Response**  
*Postgraduate Capstone Project — Indian Institute of Technology (IIT) Roorkee*

## Overview
This platform integrates multiple cybersecurity detection engines into a unified Security Operations Center (SOC) workflow using supervised and unsupervised Machine Learning and Deep Learning architectures:

1. **Network Intrusion Detection System (NIDS):** Multi-class traffic classification (`Normal`, `DDoS`, `Port Scan`, `R2L`, `U2R`) using Logistic Regression, Decision Tree, Random Forest, Artificial Neural Network (ANN), and 1D-CNN.
2. **Zero-Day Anomaly Engine:** Unsupervised Isolation Forest trained exclusively on normal baseline traffic to detect unseen outliers.
3. **Phishing URL Scanner:** 12-feature lexical and Shannon entropy extractor paired with a Random Forest binary classifier.
4. **Malware Static File Scanner:** Byte-level Shannon entropy calculator and suspicious Windows API string analyzer.
5. **IP Reputation Lookup & SOAR Playbook:** Automated MITRE ATT&CK containment steps and downloadable CSV incident logs.

## How to Run
- **Jupyter Notebook / Google Colab:** Open `AI_SOC_Prototype_Notebook.ipynb` and select **Runtime > Run all**.
- **Local Streamlit Dashboard:**
  ```bash
  pip install streamlit scikit-learn pandas numpy plotly
  streamlit run app.py
  ```
