from flask import Flask,render_template,request
app=Flask(__name__)
import joblib as jbl
import numpy as np

model=jbl.load('CanModel.pkl')

@app.route('/')
def input_form():
    return render_template('form.html')

@app.route('/predict',methods=['Post'])
def prediction():
    radius_mean= float(request.form['radius_mean'])
    texture_mean= float(request.form['texture_mean'])
    perimeter_mean= float(request.form['perimeter_mean'])
    area_mean= float(request.form['area_mean'])
    smoothness_mean= float(request.form['smoothness_mean'])
    compactness_mean= float(request.form['compactness_mean'])
    concavity_mean= float(request.form['concavity_mean'])
    concave_points_mean= float(request.form['concave_points_mean'])
    symmetry_mean= float(request.form['symmetry_mean'])
    fractal_dimension_mean= float(request.form['fractal_dimension_mean'])
    radius_se= float(request.form['radius_se'])
    perimeter_se= float(request.form['perimeter_se'])
    texture_se= float(request.form['texture_se'])
    area_se= float(request.form['area_se'])
    smoothness_se= float(request.form['smoothness_se'])
    compactness_se= float(request.form['compactness_se'])
    concavity_se= float(request.form['concavity_se'])
    concave_points_se= float(request.form['concave_points_se'])
    symmetry_se= float(request.form['symmetry_se'])
    fractal_dimension_se= float(request.form['fractal_dimension_se'])
    radius_worst= float(request.form['radius_worst'])
    texture_worst= float(request.form['texture_worst'])
    perimeter_worst= float(request.form['perimeter_worst'])
    area_worst= float(request.form['area_worst'])
    smoothness_worst= float(request.form['smoothness_worst'])
    compactness_worst= float(request.form['compactness_worst'])
    concavity_worst= float(request.form['concavity_worst'])
    concave_points_worst= float(request.form['concave_points_worst'])
    symmetry_worst= float(request.form['symmetry_worst'])
    fractal_dimension_worst= float(request.form['fractal_dimension_worst'])

    feature=np.array([[radius_mean, texture_mean, perimeter_mean, area_mean,
       smoothness_mean, compactness_mean, concavity_mean,
       concave_points_mean, symmetry_mean, fractal_dimension_mean,
       radius_se, texture_se, perimeter_se, area_se, smoothness_se,
       compactness_se, concavity_se, concave_points_se, symmetry_se,
       fractal_dimension_se, radius_worst, texture_worst,
       perimeter_worst, area_worst, smoothness_worst,
       compactness_worst, concavity_worst, concave_points_worst,
       symmetry_worst, fractal_dimension_worst]])
    predicted=model.predict(feature)
    temp=''
    if predicted[0]==[1]:
        temp='Malignant cancer'
    else:
        temp='Benign cancer'
    return render_template('form.html',Predicted_text=f'Cancer Stage : {temp}')



if __name__=='__main__':

    app.run(debug=True)
