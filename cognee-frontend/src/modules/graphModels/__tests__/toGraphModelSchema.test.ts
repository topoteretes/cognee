import { toGraphModelSchema } from "@/modules/graphModels/toGraphModelSchema";

type SchemaDef = {
  properties: {
    metadata: { default: { index_fields: string[] } };
  };
};

describe("toGraphModelSchema", () => {
  it("indexes the type marker by name, not the entity's custom indexFields", () => {
    // The marker only has name/metadata properties, so copying the entity's
    // custom indexFields onto it would point at fields it does not have and
    // the marker would silently drop out of the vector index.
    const schema = toGraphModelSchema({
      options: {},
      entities: [
        {
          name: "Person",
          indexFields: ["age"],
          fields: [{ kind: "primitive", name: "age", primitiveType: "number" }],
        },
      ],
    }) as { $defs: Record<string, SchemaDef> };

    const marker = schema.$defs.PersonType;
    expect(Object.keys(marker.properties).sort()).toEqual(["metadata", "name"]);
    expect(marker.properties.metadata.default.index_fields).toEqual(["name"]);

    // The entity itself keeps its custom indexFields.
    const person = schema.$defs.Person;
    expect(person.properties.metadata.default.index_fields).toEqual(["age"]);
  });
});
