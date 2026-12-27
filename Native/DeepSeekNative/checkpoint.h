#pragma once
#import <Foundation/Foundation.h>

namespace wd {

inline bool pinned_checkpoint(NSDictionary* manifest) {
  const auto matches = [&](NSString* kind, NSString* model_id, NSString* revision) {
    return [kind isEqual:manifest[@"modelKind"]] && [model_id isEqual:manifest[@"modelID"]] &&
           [revision isEqual:manifest[@"revision"]];
  };
  return matches(@"deepseek-v4.1", @"deepseek-ai/DeepSeek-V4.1-Flash",
                 @"dba1be0a40aa45a94ad051997016db3960a90277") ||
         matches(@"deepseek-v4.1-1017", @"deepseek-ai/DeepSeek-V4.1-Flash-1017",
                 @"1bae0e1088993b9b82de08f59de5be5a34e42170");
}

}  // namespace wd
