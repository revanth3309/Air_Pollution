import ee

print("Step 1: Script started")

try:
    ee.Initialize(project='air-pollution-491520')
    print("Step 2: EE Initialized")

    # Load ImageCollection (correct)
    collection = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')

    # Get latest image
    image = collection.first()

    info = image.getInfo()

    print("Step 3: Image fetched successfully")

except Exception as e:
    print("ERROR OCCURRED:")
    print(e)

print("Step 4: Script ended")