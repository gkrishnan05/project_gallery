// Set these to public deployment URLs when the applications are hosted.
// Leave null to show local run instructions.
const hostedDemos = { rallylens: null, sams: null };
const projects = [
 {id:"rallylens", title:"RallyLens", category:"Computer vision", art:"court",
  summary:"Tennis video analytics with court calibration, player tracking and ball trajectory review.",
  details:"A local Streamlit application for reviewing tennis footage, mapping positions onto a court and correcting tracking results.",
  tools:["Python","OpenCV","YOLO","TrackNet","Streamlit"],
  run:"cd rallylens\nstreamlit run app.py",
  setup:"Run from the RallyLens application folder with its Python dependencies and model weights installed."},
 {id:"sams", title:"SAMS", category:"Software", art:"database",
  summary:"An airline management interface for running database procedures and exploring flight operations.",
  details:"A Flask and MySQL application with stored procedures and views for airline operations, including flight and passenger records.",
  tools:["Flask","MySQL","JavaScript","HTML"],
  run:"cd NEWPhase4GUI\nflask --app app run --port 5000",
  setup:"Activate the project environment and configure the MySQL database before running."},
 {id:"diabetes", title:"Diabetes Screening", category:"Machine learning", art:"chart",
  summary:"A study of machine learning for dysglycemia screening using four NHANES survey periods.",
  details:"The team compared screening methods at the same testing budget. In the held-out Asian American subgroup, logistic regression identified 82 of 157 cases versus 60 for the USPSTF rule. This is a research result.",
  tools:["Python","scikit-learn","XGBoost","SHAP"], notebook:"notebooks/diabetes.ipynb"},
 {id:"stock", title:"Stock Price Prediction", category:"Machine learning", art:"stock",
  summary:"An LSTM time-series study of semiconductor stocks with Monte Carlo forecast simulations.",
  details:"The notebook explores historical OHLCV data, moving averages, correlations and recurrent neural networks for stock price forecasting. Simulations illustrate uncertainty.",
  tools:["Python","TensorFlow","pandas","NumPy"], notebook:"notebooks/stock.ipynb"}
];
