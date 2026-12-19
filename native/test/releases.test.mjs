import {test} from 'node:test';
import assert from 'node:assert/strict';
import {versions} from '../../site/releases.js';
function make(tag,day){
  return {tag_name:tag,published_at:'2026-12-'+day+'T14:30:00Z',assets:['_windows-x64.zip','_android-arm64-test.apk'].map(ext=>({name:'speedbowled_'+tag+ext,size:34,state:'uploaded'}))};
}
test('newest complete tags first, with exact display names',()=>{
  const previous=make('v1.0.0',12), latest=make('v1.1.0',16);
  assert.deepEqual(versions([previous,latest,latest]).map(x=>x.prefix),['speedbowled_v1.1.0','speedbowled_v1.0.0']);
  assert.deepEqual(versions([make('main',17),{...latest,draft:true},{...previous,assets:[]},{...latest,prerelease:true}]),[]);
});
