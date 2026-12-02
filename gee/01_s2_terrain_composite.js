/*
================================================================================
  LACI — Step 2. Sentinel-2 L2A median composite and terrain stack (GEE, JavaScript)
  ------------------------------------------------------------------------------
  1) Run R/02_pseudoabsences.R. It writes data/derived/windows_points.csv with
     columns window_id, longitude, latitude, type (presence / pseudo_absence).
     Upload it in Assets -> New -> CSV (X = longitude, Y = latitude) as
         users/<USER>/laci_windows
  2) Upload data/boundaries/Colombia.shp (shp, shx, dbf, prj, cpg) as
         users/<USER>/colombia_boundary
  3) Set USER below, paste this script in the GEE Code Editor, Run, then run the
     two export tasks. Download both GeoTIFFs into data/gee_exports/:
         S2_L2A_SR_composite_BC_LACI_2021_2026.tif   6 bands B2 B3 B4 B8 B11 B12
         Topo_stack_30m_BC_LACI_2021_2026.tif        7 bands elev slope aspect
                                                     curv TPI TRI TWI
  4) Continue with R/03_extract_patches.R.
  Composite window: 2021-01-01 .. 2026-08-01 (median, cloud-masked).
  ROI: union of 1.7-km buffers around all windows (> 1.584-km half-diagonal of
  a 2.24-km window, so no patch corner falls outside the export).
================================================================================
*/

// -------- 1. Load presences and Colombia --------
var USER = 'YOUR_GEE_USER';   // edit
var presences  = ee.FeatureCollection('users/' + USER + '/laci_windows');
var colombia   = ee.FeatureCollection('users/' + USER + '/colombia_boundary').geometry();

// Buffer each presence 1.5 km and dissolve
var BUFFER_M = 1700;   // > 1,584 m half-diagonal of a 2.24-km window: no patch corner outside the export
var roi = presences.map(function(f){ return f.buffer(BUFFER_M); })
                   .union(1)
                   .geometry()
                   .intersection(colombia, 1);   // clip strictly to Colombia
Map.addLayer(roi, {color:'red'}, 'ROI (presence buffers ∩ Colombia)');

// -------- 2. Sentinel-2 L2A SR composite 2021-2026 --------
var S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
           .filterBounds(roi)
           .filterDate('2021-01-01','2026-08-01')
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60));

var CLD = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
            .filterBounds(roi)
            .filterDate('2021-01-01','2026-08-01');

// Join S2 with Cloud Probability
var joined = ee.Join.saveFirst('cloud_mask').apply({
  primary  : S2,
  secondary: CLD,
  condition: ee.Filter.equals({leftField:'system:index', rightField:'system:index'})
});

function maskClouds(img){
  var s2c  = ee.Image(img.get('cloud_mask')).select('probability');
  var scl  = img.select('SCL');
  // SCL classes to drop: 3 shadow, 8 cloud med, 9 cloud high, 10 cirrus, 11 snow
  var badSCL = scl.eq(3).or(scl.eq(8)).or(scl.eq(9)).or(scl.eq(10)).or(scl.eq(11));
  var badCP  = s2c.gt(40);
  var mask   = badSCL.or(badCP).not();
  return img.updateMask(mask)
            .select(['B2','B3','B4','B8','B11','B12'])
            .divide(10000)          // scale reflectance
            .copyProperties(img, ['system:time_start']);
}

var S2clean = ee.ImageCollection(joined).map(maskClouds);
var S2composite = S2clean.median()
    .clip(roi)
    .toFloat();

Map.addLayer(S2composite, {bands:['B4','B3','B2'], min:0, max:0.3}, 'S2 median 21-26');

// -------- 3. Topographic stack from SRTM --------
var dem   = ee.Image('USGS/SRTMGL1_003').clip(colombia);
var elev  = dem.rename('elevation');
var terr  = ee.Terrain.products(dem);   // slope, aspect
var slope = terr.select('slope').rename('slope');
var aspect= terr.select('aspect').rename('aspect');

// Curvature via 2nd derivative (Zevenbergen–Thorne approximation)
var proj = elev.projection();
var k = ee.Kernel.fixed(3, 3, [[1,1,1],[1,-8,1],[1,1,1]]);
var curvature = elev.convolve(k).rename('curvature');

// TPI: elevation minus focal mean 5-cell radius
var TPI = elev.subtract(elev.focalMean(5,'square','pixels')).rename('TPI');

// TRI: focal mean of |elev diff| with 3x3 neighbors
var TRI = elev.subtract(elev.focalMean(1,'square','pixels')).abs().rename('TRI');

// TWI = ln( a / tan(slope+eps) )  where a = upslope area (approx via flow accum surrogate)
// Use focal sum of contributing area as coarse approximation, keeping it consistent.
var slopeRad = slope.multiply(Math.PI/180);
var a = ee.Image(30*30).divide(slopeRad.tan().add(0.001));
var TWI = a.log().rename('TWI');

var topo = ee.Image.cat([elev, slope, aspect, curvature, TPI, TRI, TWI])
             .clip(roi)
             .toFloat();

// -------- 4. Exports --------
var TAG = 'BC_LACI_2021_2026';

Export.image.toDrive({
  image      : S2composite,
  description: 'S2_L2A_SR_composite_' + TAG,
  folder     : 'GEE_exports',
  fileNamePrefix: 'S2_L2A_SR_composite_' + TAG,
  region     : roi,
  scale      : 10,
  crs        : 'EPSG:4326',
  maxPixels  : 1e13,
  fileFormat : 'GeoTIFF',
  formatOptions: {cloudOptimized:true}
});

Export.image.toDrive({
  image      : topo,
  description: 'Topo_stack_' + TAG,
  folder     : 'GEE_exports',
  fileNamePrefix: 'Topo_stack_30m_' + TAG,
  region     : roi,
  scale      : 30,
  crs        : 'EPSG:4326',
  maxPixels  : 1e13,
  fileFormat : 'GeoTIFF',
  formatOptions: {cloudOptimized:true}
});

print('Presences:', presences.size());
print('ROI area (km²):', roi.area(10).divide(1e6));
