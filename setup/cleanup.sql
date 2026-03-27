/*
=============================================================================
Snowflake 分散機械学習ハンズオン - クリーンナップ
=============================================================================
*/

USE ROLE ACCOUNTADMIN;

DROP DATABASE IF EXISTS DIST_ML_HOL_DB;
DROP WAREHOUSE IF EXISTS DIST_ML_HOL_WH;
DROP COMPUTE POOL IF EXISTS DIST_ML_HOL_POOL;
DROP ROLE IF EXISTS DIST_ML_HOL_ROLE;
DROP API INTEGRATION IF EXISTS GIT_API_INTEGRATION_DIST_ML;

SELECT '🧹 クリーンナップ完了！' AS STATUS;
