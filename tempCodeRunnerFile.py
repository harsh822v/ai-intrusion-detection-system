rf_model.fit(X_train_scaled,y_train)

y_pred = rf_model.predict(X_test_scaled)