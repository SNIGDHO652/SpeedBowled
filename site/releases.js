export const repo='SNIGDHO652/SpeedBowled';
export const base='https://github.com/'+repo+'/releases';
export function versions(input){
  const seen=new Set(), rows=[];
  for(const release of input){
    const tag=release.tag_name;
    if(release.draft||release.prerelease||!/^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/.test(tag)||seen.has(tag))continue;
    const prefix='speedbowled_'+tag;
    const assets=new Set((release.assets||[]).filter(a=>a.state==='uploaded'&&a.size>0).map(a=>a.name));
    const android=prefix+'_android-arm64-test.apk',windows=prefix+'_windows-x64.zip';
    if(!assets.has(android)||!assets.has(windows)||!Date.parse(release.published_at))continue;
    seen.add(tag);
    rows.push({tag,prefix,android,windows,date:release.published_at});
  }
  return rows.sort((a,b)=>Date.parse(b.date)-Date.parse(a.date));
}
